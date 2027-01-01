#!/usr/bin/env python3
"""Phase V's registration: its design, rules, predictions and the figures they rest on, from committed records.

    python3 analysis/v_predictions.py              the figures, committed as analysis/v_predictions_output.md
    python3 analysis/v_predictions.py --section    PREREGISTRATION.md's Phase V section

Phase V runs depths 1, 2 and 3 against no speculation with two and four requests in flight, thinking on and
thinking off, on 100 prompts no run has used (bench/v_prompts.py). Unlike Phase S, a comparison in flight uses
every sub-block, the repeated ones included. Standard library only.
"""
from __future__ import annotations

import io
import json
import math
import random
import statistics as st
import sys
from contextlib import redirect_stdout
from functools import lru_cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import d_report as D  # noqa: E402
import g_predictions as GP  # noqa: E402
import n_predictions as NP  # noqa: E402
import p_predictions as PP  # noqa: E402
import q_predictions as QP  # noqa: E402
import r_predictions as R  # noqa: E402
import s_judge as SJ  # noqa: E402
import s_predictions as S  # noqa: E402
import s_report as SR  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

PROMPTS = "bench/prompts/v_prompts.jsonl"
PROMPTS_SHA = "8cc9e3bde2157077dc8b1700417444ed5de33dfe9c41716914471e36307c7948"
RUN_S = "results/s1_20261229_032951"                 # the run Phase S judged
RUN_R = S.RUN_R
RUN_P = "results/p1_20261218_092059"

# ------------------------------------------------------------------ the design ----
SEED = 20270103
CONDITIONS = ("c2", "c4", "c2-off", "c4-off")
COND_TEXT = {"c2": "thinking on, two requests in flight", "c4": "thinking on, four requests in flight",
             "c2-off": "thinking off, two requests in flight", "c4-off": "thinking off, four requests in flight"}
LEVEL = {"c2": 2, "c4": 4, "c2-off": 2, "c4-off": 4}
THINKS = {"c2": True, "c4": True, "c2-off": False, "c4-off": False}
SUFFIX = {c: ("" if THINKS[c] else PP.THINK_OFF) + f"-c{LEVEL[c]}" for c in CONDITIONS}
DEPTHS = (1, 2, 3)
KEYS = (0,) + DEPTHS                                 # 0: no speculation
SQUARES = 2                                          # two 4 x 4 Williams squares a condition
SUB_BLOCKS = 4 * SQUARES
# the control: no speculation against itself at four in flight, one with thinking on and one with it off
AA_CONDITIONS = ("aa", "aa-off")
AA_LEVEL = 4
AA_SUB_BLOCKS = 4
AA_THINKS = {"aa": True, "aa-off": False}

# ------------------------------------------------------------------ the rules ----
E_LEVEL = 1 - 0.05 / (len(DEPTHS) * len(CONDITIONS))    # family E, twelve arms, two-sided
N_LEVEL = 1 - 0.10 / len(CONDITIONS)                    # families L and U, four each: 98.75 % one-sided
NEAR = S.NEAR
WORTH_IT = S.WORTH_IT
RANGE_Z = S.RANGE_Z
AA_BAND = (0.99, 1.01)                                  # the control's estimate must lie within, ends included
MIN_SUB_F = S.MIN_SUB_F                                 # sub-blocks a comparison needs, of 8
VERDICT_P = 0.8

need = R.need


def base_name(depth: int) -> str:
    return NP.arm("qwen4", depth)


def arm(depth: int, cond: str) -> str:
    return base_name(depth) + SUFFIX[cond]


def aa_arm(cond: str, k: int) -> str:
    """The control's name k (1 or 2): no speculation, the same argv and bodies as at four in flight."""
    return base_name(0) + f"-aa{k}" + ("" if AA_THINKS[cond] else PP.THINK_OFF) + f"-c{AA_LEVEL}"


ARMS = tuple(arm(d, c) for c in CONDITIONS for d in KEYS)
AA_ARMS = tuple(aa_arm(c, k) for c in AA_CONDITIONS for k in (1, 2))


def squares(seed: int = SEED) -> dict[str, list[list[str]]]:
    """Each condition's sub-blocks: the runner's 4 x 4 Williams square over its arms, its rows shuffled by the
    one generator, drawn c2, c4, c2-off, c4-off, then each again."""
    rng = random.Random(seed)
    out: dict[str, list[list[str]]] = {c: [] for c in CONDITIONS}
    for _ in range(SQUARES):
        for c in CONDITIONS:
            names = [arm(d, c) for d in KEYS]
            rows = [[names[i] for i in r] for r in GP.williams(len(names))]
            rng.shuffle(rows)
            out[c] += rows
    return out


def aa_orders(cond: str) -> list[list[str]]:
    """The control's sub-blocks: the two names, each first in two of the four."""
    pair = [aa_arm(cond, 1), aa_arm(cond, 2)]
    return [pair if k % 2 == 0 else pair[::-1] for k in range(AA_SUB_BLOCKS)]


def schedule(seed: int = SEED) -> list[dict]:
    """Every sub-block in the order it runs. Super-block s opens with a control sub-block (thinking on where s is
    even, off where s is odd, its sub-block s // 2), then holds sub-block s of the four conditions, rotated left
    by s mod 4."""
    sq = squares(seed)
    orders = {c: aa_orders(c) for c in AA_CONDITIONS}
    out = []
    for s in range(SUB_BLOCKS):
        here = [(c, s) for c in CONDITIONS]
        here = here[s % 4:] + here[:s % 4]
        aa = AA_CONDITIONS[s % 2]
        here.insert(0, (aa, s // 2))
        for c, k in here:
            arms = orders[c][k] if c in AA_CONDITIONS else sq[c][k]
            out.append({"super": s, "cond": c, "sub": k, "arms": arms,
                        "after": out[-1]["arms"][-1] if out else None, "after_cond": out[-1]["cond"] if out else None})
    return out


# ------------------------------------------------------------------ the decision ----
def aa_holds(m: float | None) -> bool | None:
    """The control holds when its estimate, on the log scale m, lies within the band; None: not judged."""
    return None if m is None else math.log(AA_BAND[0]) <= m <= math.log(AA_BAND[1])


decision = S.decision                                  # Phase S's rule; its known negative is the control here


# ------------------------------------------------------------------ the records ----
@lru_cache(maxsize=None)
def prompts() -> tuple[tuple[str, str], ...]:
    raw = R.pinned(PROMPTS, PROMPTS_SHA).decode("utf-8")
    out = tuple((x["tag"], x["kind"]) for x in (json.loads(y) for y in raw.split("\n") if y))
    need(len(out) == 100 and len({t for t, _ in out}) == 100, f"{PROMPTS}: not 100 prompts")
    need(not {t for t, _ in out} & ({t for t, _ in R.prompts()} | {t for t, _ in S.prompts()}),
         f"{PROMPTS}: a prompt of Phase H's or Phase S's")
    return out


@lru_cache(maxsize=None)
def s_data() -> dict:
    data = SR.load(ROOT / RUN_S)
    need(not data["material"] and not data["problems"], f"{RUN_S}: {(data['material'] + data['problems'])[:2]}")
    return data


def prompt_var(data: dict, a: str, b: str, subs: int) -> float:
    """The pooled within-kind variance of one value a prompt: its mean, over the sub-blocks holding both, of the
    log rate of a's request less that of b's."""
    kinds = dict(S.prompts())
    by: dict[str, list[float]] = {}
    for t in data["order"]:
        v = [D.rate(data["tab"][(a, s, t)]["row"]) - D.rate(data["tab"][(b, s, t)]["row"])
             for s in range(subs) if (a, s, t) in data["tab"] and (b, s, t) in data["tab"]]
        if v:
            by.setdefault(kinds[t], []).append(st.fmean(v))
    n = sum(len(g) for g in by.values())
    return sum((x - st.fmean(g)) ** 2 for g in by.values() for x in g) / (n - len(by))


def s_flight(top: int, bottom: int, cond: str) -> dict:
    """Phase S's own estimate of depth `top` over `bottom` at two or four in flight, every sub-block kept."""
    data = s_data()
    rates = SJ.full_rates(data)
    a, b = S.arm(top, cond), S.arm(bottom, cond)
    logs = [math.log(rates[(a, s)] / rates[(b, s)]) for s in range(S.SUB_BLOCKS[cond])]
    return {"m": st.fmean(logs), "se": st.stdev(logs) / math.sqrt(len(logs)), "sd": st.stdev(logs),
            "var_w": prompt_var(data, a, b, S.SUB_BLOCKS[cond])}


def s_single(top: int, bottom: int, cond: str) -> dict:
    """Phase S's estimate of depth `top` over `bottom` at one in flight, thinking on or off."""
    data = s_data()
    a, b = S.arm(top, cond), S.arm(bottom, cond)
    e = SJ.one_estimate(data, a, b, SJ.left_out(data)[cond], S.E_LEVEL if bottom == 0 else S.N_LEVEL)
    need(e["judged"], f"{RUN_S}: {a} over {b} not judged")
    return {"m": e["m"], "se": e["se"], "var_w": prompt_var(data, a, b, S.SUB_BLOCKS[cond])}


def stand_ins(top: int, bottom: int, cond: str) -> list[dict]:
    """The figures the predictions rest on for one comparison of this phase, each with the variance of this
    phase's estimate around it (`pred`): the other 100 prompts' within-kind spread, twice since both sets are
    draws, the earlier run's error and this run's sub-blocks, the latter from Phase S's spread at the level.

    With thinking on: Phase S's own run, and Phase R's where it ran both depths. With thinking off no run has put
    requests in flight, so the figure is Phase S's thinking-off ratio at one request in flight times the ratio of
    its thinking-on ratios at the level and at one in flight, with half that transferred effect's size added to
    the allowances."""
    level = f"c{LEVEL[cond]}"
    f = s_flight(top, bottom, level)
    se_v = f["sd"] / math.sqrt(SUB_BLOCKS)
    if THINKS[cond]:
        pred = math.sqrt(2 * f["var_w"] / 100 + f["se"] ** 2 + se_v ** 2)
        out = [{"name": "S", "g": math.exp(f["m"]), "pred": pred, "se_run": se_v, "df": SUB_BLOCKS - 1,
                "build": 0.0}]
        if (top, bottom) in ((1, 0), (2, 0), (1, 2)):
            out.append(S.stand_in(r_records(level), top, bottom, level, "R", 0.0))
        return out
    off, on = s_single(top, bottom, "off"), s_single(top, bottom, "on")
    shift = f["m"] - on["m"]
    pred = math.sqrt(2 * off["var_w"] / 100 + off["se"] ** 2 + f["se"] ** 2 + on["se"] ** 2 + se_v ** 2)
    return [{"name": "S, transferred", "g": math.exp(off["m"] + shift), "pred": pred, "se_run": se_v,
             "df": SUB_BLOCKS - 1, "build": abs(shift) / 2}]


@lru_cache(maxsize=None)
def r_records(level: str) -> tuple:
    names = {0: R.arm("base", level), 1: R.arm("new1", level), 2: R.arm("new2", level)}
    return R.load(RUN_R, tuple(names.values()), S.BLOCKS_R), names


def p_above(sts: list[dict], session: float, level: float, floor: float) -> float:
    """The lowest probability, over the stand-ins and the allowances' two signs, that an interval of `level` lies
    above `floor` (a ratio)."""
    return min(R.phi((math.log(x["g"]) + sign * (session + x["build"]) - math.log(floor)
                      - R.tq(1 - (1 - level) / 2, x["df"]) * x["se_run"]) / x["pred"])
               for x in sts for sign in (-1, 1))


def aa_probability(sd: float) -> float:
    """The probability that the control holds, its sub-blocks' log ratios spread as `sd`."""
    half = min(-math.log(AA_BAND[0]), math.log(AA_BAND[1]))
    return 2 * R.phi(half / (sd / math.sqrt(AA_SUB_BLOCKS))) - 1


# ------------------------------------------------------------------ what a repeated response does ----
def loop_runs() -> dict[str, str]:
    return {"S": RUN_S, "R": RUN_R, "P": RUN_P}


@lru_cache(maxsize=None)
def loop_rows() -> tuple:
    """Every arm-run with requests in flight of Phases S, R and P: its arm, its full-load rate, its requests,
    each with whether Phase S's detector marks it."""
    out = []
    for key, run in loop_runs().items():
        paths = sorted(f.relative_to(ROOT).as_posix() for f in (ROOT / run / "sq1").glob("*__rep*.json"))
        R.tracked(paths)
        for rel in paths:
            d = json.loads((ROOT / rel).read_text(encoding="utf-8"))
            if (d.get("concurrency") or 1) < 2:
                continue
            name, rep = Path(rel).stem.split("__rep")
            depth = R.depth_of(name)
            rows = [{"tag": r.get("tag"), "n": r.get("predicted_n") or 0, "ms": r.get("predicted_ms"),
                     "loop": R.collapse(r, depth) is not None} for r in d.get("rows") or []]
            window = D.full_load_window(d.get("rows") or [])
            need(window is not None, f"{rel}: no full-load window")
            out.append((key, name, int(rep), depth, window["rate"], rows))
    return tuple(out)


def loop_effects() -> dict:
    """How far a repeated response moves what is judged: a looped request against the same prompt's other
    requests in the same run and arm, an arm-run with a loop against the same arm's arm-runs without one, and
    every Phase S comparison over all sub-blocks against the same over the sub-blocks without a loop."""
    rows = loop_rows()
    mtp = [x for x in rows if x[3] > 0]
    by_prompt: dict[tuple, tuple[list, list]] = {}
    tokens = {(k, a, b): sum(r["n"] for r in rs) for k, a, b, _, _, rs in mtp}
    for k, a, b, _, _, rs in mtp:
        for r in rs:
            by_prompt.setdefault((k, a, r["tag"]), ([], []))[r["loop"]].append((r, (k, a, b)))
    faster, share = [], []
    for clean, looped in by_prompt.values():
        if not clean or not looped:
            continue
        base = st.fmean(math.log(r["n"] / r["ms"]) for r, _ in clean)
        for r, run in looped:
            faster.append(math.log(r["n"] / r["ms"]) - base)
            share.append(r["n"] / tokens[run])
    by_arm: dict[tuple, list] = {}
    for k, a, _, _, rate, rs in mtp:
        by_arm.setdefault((k, a), []).append((sum(r["loop"] for r in rs), math.log(rate)))
    shift = []
    for runs in by_arm.values():
        clean = [x for n, x in runs if n == 0]
        if clean:
            shift += [x - st.fmean(clean) for n, x in runs if n]
    s_rates = {(a, b): rate for k, a, b, _, rate, _ in rows if k == "S"}
    s_hits = {(a, b) for k, a, b, depth, _, rs in rows if k == "S" and depth > 0 and any(r["loop"] for r in rs)}
    gaps = []
    for c in ("c2", "c4"):
        for top, bottom in ((1, 0), (2, 0), (3, 0), (1, 2), (2, 3)):
            a, b = S.arm(top, c), S.arm(bottom, c)
            logs = [(math.log(s_rates[(a, i)] / s_rates[(b, i)]), (a, i) in s_hits or (b, i) in s_hits)
                    for i in range(S.SUB_BLOCKS[c])]
            clean = [x for x, hit in logs if not hit]
            if clean:
                gaps.append(st.fmean(x for x, _ in logs) - st.fmean(clean))
    need(bool(faster) and bool(shift) and bool(gaps), "no looped request, arm-run or comparison to measure")
    return {"requests": len(faster), "faster": math.exp(st.fmean(faster)) - 1, "share": st.fmean(share),
            "arm_runs": len(shift), "shift": math.exp(st.fmean(shift)) - 1,
            "gaps": len(gaps), "gap_mean": math.exp(st.fmean(gaps)) - 1,
            "gap_max": max(math.exp(abs(g)) - 1 for g in gaps)}


def s_every_sub_block() -> dict:
    """{c2, c4: the depth Phase S's rule would give its judged run there with every sub-block kept}. A description:
    Phase S's conclusions stand."""
    out = SJ.judge(s_data())
    got = {}
    for c in ("c2", "c4"):
        comps = {(x["family"], x["depths"]): x["unremoved"] for x in out["comparisons"] if x["cond"] == c}
        eligible = {d: comps[("E", (d, 0))]["lo"] > math.log(WORTH_IT) for d in DEPTHS}
        slower = {d: comps[(f, (d, d + 1))]["hi"] < math.log(NEAR) for d, f in ((1, "L"), (2, "U"))}
        got[c] = S.decision(True, eligible, slower)["depth"]
    return got


# ------------------------------------------------------------------ time ----
def floors() -> dict:
    """{depth: the load pilot's acceptance floor}: Phase S's, from the records it reads them from."""
    return S.floors(S.records())


def error_rates() -> dict:
    """The nominal chance of an error in the direction tested: at a condition E's three arms and L and U, and over
    the four conditions, by the union bound."""
    condition = len(DEPTHS) * (1 - E_LEVEL) / 2 + 2 * (1 - N_LEVEL) / 2
    return {"condition": condition, "all": len(CONDITIONS) * condition}


def minutes() -> dict:
    """The mean arm-run of each Phase S arm, first request's start to last answer, and the mean gap between an
    arm-run and the next. Thinking off in flight has not run: its arm-runs are taken as the thinking-on ones at
    the level, scaled by the depth's thinking-off share of the thinking-on time at one in flight."""
    data = s_data()
    spans = []
    for (_, a, _), x in data["runs"].items():
        rs = x["res"]["rows"]
        spans.append((min(r["t_start"] for r in rs), max(r["t_end"] for r in rs), a))
    spans.sort()
    per: dict[str, list[float]] = {}
    for t0, t1, a in spans:
        per.setdefault(a, []).append((t1 - t0) / 60)
    mean = {a: st.fmean(v) for a, v in per.items()}
    gap = st.median((b[0] - a[1]) / 60 for a, b in zip(spans, spans[1:]))
    out = {}
    for d in KEYS:
        ratio = mean[S.arm(d, "off")] / mean[S.arm(d, "on")]
        for c in CONDITIONS:
            on = mean[S.arm(d, f"c{LEVEL[c]}")]
            out[(d, c)] = on if THINKS[c] else on * ratio
    return {"arm": out, "gap": gap}


def run_hours() -> float:
    m = minutes()
    total = 0.0
    for x in schedule():
        for name in x["arms"]:
            if x["cond"] in AA_CONDITIONS:
                c = f"c{AA_LEVEL}" + ("" if AA_THINKS[x["cond"]] else "-off")          # the control's condition
                total += m["arm"][(0, c)] + m["gap"]
            else:
                total += m["arm"][(R.depth_of(name), x["cond"])] + m["gap"]
    return total / 60


# ------------------------------------------------------------------ the predictions ----
def joined(items: list[str]) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def where(conds: list[str]) -> str:
    """The conditions, in words: thinking on at two and four requests in flight, and so on."""
    words = {2: "two", 4: "four"}
    parts = []
    for think, name in ((True, "thinking on"), (False, "thinking off")):
        levels = [LEVEL[c] for c in conds if THINKS[c] == think]
        if levels:
            parts.append(f"with {name} at {joined([words[n] for n in levels])} requests in flight")
    return joined(parts)


def depths(ds: list[int]) -> str:
    return ("depth " if len(ds) == 1 else "depths ") + joined([str(d) for d in ds])


def predictions(v: dict) -> list[str]:
    """The numbered list, as the section prints it."""
    rg = lambda k: f"{v['range'][k]['lo']:.2f} to {v['range'][k]['hi']:.2f}"
    need(v["aa"]["p"] >= VERDICT_P, "the control is not predicted to hold")
    out = ["The control holds with thinking on and with thinking off."]
    faster = {c: [d for d in DEPTHS if v["prob"][(d, 0, c)]["faster"] >= VERDICT_P] for c in CONDITIONS}
    groups: dict[tuple, list[str]] = {}
    for c in CONDITIONS:
        groups.setdefault(tuple(faster[c]), []).append(c)
    text = "Family E: " + "; ".join(f"{depths(list(ds))} {'is' if len(ds) == 1 else 'are'} faster than no "
                                    f"speculation {where(cs)}" for ds, cs in groups.items() if ds) + "."
    short = [f"{depths([d for d in DEPTHS if d not in faster[c]])} {where([c])}"
             for c in CONDITIONS if len(faster[c]) < len(DEPTHS)]
    out.append(text + (f" Not predicted: {'; '.join(short)}." if short else ""))
    out.append("Depth 2 over no speculation rounds to " + "; ".join(
        f"{rg((2, 0, c))} {where([c])}" for c in CONDITIONS) + ".")
    shown = [c for c in CONDITIONS if v["prob"][(1, 2, c)]["shown"] >= VERDICT_P]
    rest = [c for c in CONDITIONS if c not in shown]
    out.append(f"Family L, depth 1 against depth 2: depth 1 shown more than 2 % slower {where(shown)}, its estimate "
               "rounding within " + "; ".join(f"{rg((1, 2, c))} {where([c])}" for c in shown)
               + (f". Not predicted: {where(rest)}." if rest else "."))
    said = {c: ("not shown" if v["prob"][(2, 3, c)]["not shown"] >= VERDICT_P else
                "shown" if v["prob"][(2, 3, c)]["shown"] >= VERDICT_P else None) for c in CONDITIONS}
    not_shown = [c for c in CONDITIONS if said[c] == "not shown"]
    need(not [c for c in CONDITIONS if said[c] == "shown"], "family U predicts a depth shown slower, unwritten here")
    rest = [c for c in CONDITIONS if c not in not_shown]
    out.append(f"Family U, depth 2 against depth 3: depth 2 not shown more than 2 % slower {where(not_shown)}, "
               "its estimate rounding within " + "; ".join(f"{rg((2, 3, c))} {where([c])}" for c in not_shown)
               + (f". Not predicted: {where(rest)}." if rest else "."))
    borne = [c for c in ("c2", "c4") if v["borne"][c] >= VERDICT_P]
    off = [c for c in ("c2-off", "c4-off") if v["borne"][c] >= VERDICT_P]
    need(borne == ["c2", "c4"] and not off, "the borne-out sentence is written for thinking on alone")
    out.append(f"Depth 2 is borne out {where(borne)}. Which depth the rule gives with thinking off is not "
               "predicted.")
    return out


# ------------------------------------------------------------------ the text ----
def pct(x: float) -> str:
    return f"{100 * x:.2f}"


HEADING = ("## Phase V: draft depth with two and four requests in flight, thinking on and off, on prompts no run "
           "has used")


def section(v: dict) -> str:
    """PREREGISTRATION.md's Phase V section."""
    lines: list[str] = []
    p = lambda text="": lines.append(text)
    lo = v["loops"]
    p(HEADING)
    p()
    p("Registered before any Phase V load pilot or run: none had taken place when this was first committed, and no "
      "prompt of its file had been sent to a server. Every planning figure below is printed by "
      "`analysis/v_predictions.py` from committed records, its output is `analysis/v_predictions_output.md`, and "
      "`python3 analysis/v_predictions.py --section` prints this section whole. The harness is written after this "
      "text; what it must do is listed under \"What the harness must do\". Any later revision is listed at the end "
      "of this section with what had run by then.")
    p()
    p("**Why.** With two and four requests in flight Phase S made no decision: an MTP arm repeated a response in "
      "some sub-blocks, Phase S's rule removed those sub-blocks from the arm's comparisons, and at neither number "
      "did a comparison between two depths keep the four sub-blocks it needs. With thinking off, no run of this "
      "study has put more than one request in flight.")
    p()
    p("**Questions.** At each of four conditions (thinking on and thinking off, each with two and with four "
      "requests in flight), on Phase N's build and argv at stock clocks and 420 W, at temperature 0, with the new "
      "file and responses of up to 2,048 tokens, on the prompts below:")
    p()
    p("- E: is each of depths 1, 2 and 3 faster than no speculation, and by more than 1 %?")
    p("- L: is depth 1 more than 2 % slower than depth 2?")
    p("- U: is depth 2 more than 2 % slower than depth 3?")
    p()
    p("**A rule changed after Phase S's data.** Phase V keeps every sub-block, one with a repeated response "
      "(Phase R's \"Collapse\") included. This was decided after reading Phase S's data, and it is applied to "
      f"prompts no run has used. In the MTP arms of Phases S, R and P in flight, a repeated request decodes "
      f"{100 * lo['faster']:.1f} % faster than the same prompt's other requests of the same run and arm and holds "
      f"{100 * lo['share']:.1f} % of its arm-run's tokens; an arm-run with one differs from the same arm's arm-runs without one by "
      f"{100 * lo['shift']:+.2f} % ({lo['arm_runs']} arm-runs); and over Phase S's {lo['gaps']} comparisons in "
      f"flight that can be computed both ways, every sub-block against the sub-blocks without a repeat differs by "
      f"{100 * lo['gap_mean']:+.2f} % on average and {100 * lo['gap_max']:.2f} % at most, against the 2 % margin of "
      f"L and U. Under this rule Phase S's judged run would give depth {v['every']['c2']} at two and depth "
      f"{v['every']['c4']} at four requests in flight; Phase S's conclusions stand. Repeated responses are counted "
      "and listed as before, and each comparison is also given without the sub-blocks in which one of its MTP arms "
      "holds one, as Phase S removed them, with no verdict.")
    p()
    p(f"**The prompts.** `{PROMPTS}` (sha256 `{PROMPTS_SHA}`), which `bench/v_prompts.py` chooses by Phase H's "
      "rule from Phase H's three pinned sources, as Phase S did: where Phase H took the ten eligible items of each "
      "of its ten kinds with the lowest keys and Phase S the next ten, Phase V takes the ten after those. An item "
      "whose text is one of Phase H's or Phase S's, or one already taken, is passed over. The 100 prompts share no "
      "tag and no text with theirs, and are sent in key order.")
    p()
    p("**The build, the file and the server.** As Phase S's for requests in flight: upstream llama.cpp at "
      "4897f076248f6198d9d1f0679f5c2219156f9aa8 with its build record and checks, and Phase N's argv for its Qwen4 "
      "arm with `--parallel N -cb` and `-c` at N times 16384 at N in flight. The model is the new file of "
      "`unsloth/Qwen4-35B-A3B-GGUF` (`models/UD-IQ4_XS-mtp1207/`, revision "
      "9bf175881f7277a5721b020e78d42b0983b07cb1) alone, its splits checked against the sha256 and sizes Phase R "
      "registered. A depth-n arm is Phase N's argv with `--spec-draft-n-max n --spec-draft-n-min 1`, greedy drafts, "
      "`--spec-draft-p-min 0`.")
    p()
    p(f"**Arms.** {len(ARMS) + len(AA_ARMS)}, in one invocation of the driver: four for each condition and the "
      "control's four names.")
    p()
    names = [(arm(d, c), f"{'no speculation' if d == 0 else f'depth {d}'}, {COND_TEXT[c]}")
             for c in CONDITIONS for d in KEYS]
    names += [(aa_arm(c, k), f"the control, name {k}, thinking {'on' if AA_THINKS[c] else 'off'}, no speculation "
               "at four requests in flight") for c in AA_CONDITIONS for k in (1, 2)]
    for i, (a, what) in enumerate(names, 1):
        p(f"{i}. `{a}`: {what}")
    p()
    p("**The control.** No speculation against itself at four requests in flight, under two names of its own with "
      f"the argv and request bodies of that condition's arm. With thinking on and with thinking off, {AA_SUB_BLOCKS} "
      "sub-blocks each, each name first in two. The estimate is the mean over the sub-blocks of the log ratio of "
      f"name 2's rate to name 1's, and the control holds when it lies within {AA_BAND[0]} to {AA_BAND[1]}, ends "
      "included. A "
      "control that fails or cannot be estimated withholds every verdict of its thinking mode's two conditions. "
      f"It cannot be estimated unless all {AA_SUB_BLOCKS} of its sub-blocks are counted for both names.")
    p()
    p("**Schedule.** Every condition's arms run in two 4 x 4 Williams squares (8 sub-blocks), so within a condition "
      "each arm takes each position and follows each other arm equally often. The rows are the runner's "
      "`williams_square` over each condition's arms in the order listed above, shuffled with one "
      f"`random.Random({SEED})`, drawn for c2, c4, c2-off, c4-off, then each again. The {len(v['schedule'])} "
      f"sub-blocks run in {SUB_BLOCKS} super-blocks of five: a control sub-block (thinking on where the "
      "super-block's number s, counted from 0, is even, off where it is odd, its sub-block s // 2), then sub-block s of the four "
      "conditions rotated left by s mod 4. `analysis/v_predictions_output.md` lists them. A comparison's block is "
      "the sub-block, and every comparison is within one condition.")
    p()
    p("**Requests.** Phase S's for requests in flight, on the prompts above: each prompt once an arm-run, in the "
      "file's order, temperature 0, `cache_prompt` false, streamed; thinking off by `chat_template_kwargs "
      "{\"enable_thinking\": false}` in a `-think0` arm; N client workers draw from one queue, worker w naming slot "
      "w, and the warm-up is N requests at once.")
    p()
    p("**Rules.** Phase S's for requests in flight apply (Phase R's \"Rules\" and \"Rates and estimates\", its "
      "crash classes and retry rounds, each MTP arm tested against its condition's baseline), with these changes. "
      "An arm-run's rate is its rate while the server is full, over every request. A repeated response is counted "
      "and listed, and removes nothing. With thinking off, a response holding reasoning text, of a counted "
      "arm-run or not, leaves the two thinking-off conditions without verdicts. A response under 32 tokens is "
      "counted and listed; the 32-token "
      "rule of one request in flight does not apply, since here the unit is the arm-run. A comparison needs "
      f"{MIN_SUB_F} of its {SUB_BLOCKS} sub-blocks counted for both arms.")
    p()
    p(f"**Families.** Bonferroni within each, none across them. E: each of the twelve MTP arms against its "
      f"condition's baseline at {pct(E_LEVEL)} % two-sided; faster when the interval lies above 1, eligible when "
      f"its lower end is above {WORTH_IT}. L, depth 1 over depth 2, and U, depth 2 over depth 3, four comparisons "
      f"each, one a condition, each at {pct(1 - (1 - N_LEVEL) / 2)} % one-sided (the ends of the two-sided "
      f"{pct(N_LEVEL)} % interval): shown more than 2 % slower when the upper end lies below {NEAR}. Each estimate "
      "is the mean over sub-blocks of the log ratio of the two arm-runs' rates, with a t interval on one fewer "
      "degrees of freedom than sub-blocks. Where the lower end of L's or U's lies above 0.98, the report says the "
      "first of the two is shown not more than 2 % slower than the second (described, not judged).")
    p()
    p("**Decision.** Phase S's rule at each condition: the smallest eligible depth that is not shown more than 2 % "
      "slower than an eligible next one; no speculation if no depth is eligible; depth 1 is not judged against "
      "depth 3. An arm that fails the crash rule is not eligible, and a comparison with it reads as not shown. There "
      "is no decision at a condition where a depth that does not fail the crash rule is not judged against no "
      "speculation, or where L or U between two arms that do not fail it is not judged; none at any condition when "
      "no verdicts are computed; and none in a thinking mode whose control fails or cannot be estimated. Depth 2 "
      "is **borne out** with thinking on at a condition when the rule gives depth 2 there, neither depth 1 nor "
      "depth 3 fails the crash rule, L was judged, and U was judged and does not show depth 2 more than 2 % slower "
      "than depth 3.")
    p()
    p("**What the README says.** With thinking on, at two and at four requests in flight, its setting of depth 2 is "
      "said to be borne out on these prompts, or not, with what they showed and any depth that failed the crash "
      "rule; where there is no decision, that the new prompts did not decide it. With thinking off, where the rule "
      "gives a depth, that these prompts chose it for that number in flight, and that the choice has not been "
      "tested on others; where there is no decision, that the phase did not decide it. This phase changes no "
      "setting by itself.")
    p()
    p("**No verdicts, stopped runs, reruns and activity.** Phase R's paragraphs of those names apply, with "
      "`analysis/v_report.py`, this phase's arms, files and load pilot, and `ACTIVITY.txt` written before the "
      "report first prints a run's report. Where Phase R's name the known negative, this phase reads the two "
      "controls: a completed run with no breach of the activity rule, in which either control fails or cannot be "
      "estimated, is not run again under this text unless its build, files, prompts, design or manifest settings "
      "were not the registered ones.")
    p()
    p("**Scoring.** Each range and direction in the numbered list, and the prediction that depth 2 is borne out, "
      "is scored on its own. A range holds when the comparison's estimate, rounded half up to two decimals, lies "
      "within it, ends included; a direction holds when the verdict is it; the last holds at a condition when its "
      "decision bears depth 2 out. The first holds or fails as the controls do, and is not scored when one cannot "
      "be estimated or the run's build, file, prompts, design or manifest settings are not the registered ones. No "
      "other is scored when no verdicts are computed; nor one for a thinking mode whose control fails; nor a range "
      "or direction when its comparison is not judged or uses an arm that fails the crash rule; nor the last at a "
      "condition without a decision.")
    p()
    p("**Load pilot.** Before the run, `D_PILOT=load-v1`, with the offsets at 0, starts each of the "
      f"{len(ARMS) + len(AA_ARMS)} arms once with the run's argv and request bodies, warms it up and sends the "
      "first two prompts of Phase H's file, and each MTP arm 20 further prompts of that file, those Phase P's pilot "
      "sent. No prompt of Phase V's file reaches a server before the run. The pilot is checked for every arm as "
      "Phase S's was: each depth-n arm's logged `n_max` is n, over its first two prompts each MTP arm "
      "accepts at least its floor, "
      + ", ".join(f"{v['floors'][d]:.3f} at depth {d}" for d in DEPTHS)
      + ", and no response of a `-think0` arm holds reasoning text. Phase S's rules on repeating a failed pilot, and on a crash or a hang, "
      "apply.")
    p()
    p("**Error rates.** At a condition L and U can each err in the direction tested, and E over its three arms in "
      f"the direction of a gain: at the nominal levels at most {100 * v['errors']['condition']:.3f} % a condition "
      f"and {100 * v['errors']['all']:.1f} % over the four, by the union bound. Bearing depth 2 out is not finding "
      "it the best of the three.")
    p()
    p("**Predictions.** From `analysis/v_predictions.py`, a derivation and not evidence; the numbered list below is "
      f"printed there word for word. Each range is exp(ln g +- ({RANGE_Z} sd + s + a)) spanning every stand-in the "
      "output "
      "lists: sd combines the spread of another 100 prompts of the same kinds and each run's sub-blocks, s is the "
      f"session allowance of {100 * v['session']:.2f} %, and a is an allowance for a stand-in that did not run its "
      "condition. With thinking on the stand-ins are Phase S's and Phase R's runs, so those predictions repeat what "
      "was seen on other prompts. With thinking off no run of this study has put requests in flight: each figure is Phase S's "
      "ratio at one request in flight times the change its thinking-on ratios made from one in flight to that "
      "number, with a allowing half that change. A direction is predicted only where that outcome has probability "
      f"at least {VERDICT_P} for every stand-in and both signs of the allowances.")
    p()
    for i, x in enumerate(predictions(v), 1):
        p(f"{i}. {x}")
    p()
    p(f"**Size and precision.** At the widest spread between sub-blocks Phase S showed in flight "
      f"({100 * v['aa']['sd_max']:.2f} %), the end of L's or U's interval lies about {100 * v['half']:.2f} % from "
      f"its estimate, and one whose true ratio is 0.97 is shown more than 2 % slower with probability "
      f"{v['power3']:.2f}. The "
      "estimator has no term for the choice of prompts: the verdicts are about these 100 prompts, and only the "
      "ranges above allow for another 100.")
    p()
    p(f"**Cost.** The arm-runs and the gaps between them take about {v['hours']:.1f} h, from Phase S's arm-run "
      "times, a thinking-off arm in flight taken as its thinking-on time at the same number in flight, times its "
      "depth's ratio of thinking-off to thinking-on time at one in flight. Preflight and load pilot are extra. An overrun runs to completion.")
    p()
    p("**Described, not judged.** Every ratio beside the same ratio from Phases S and R, with and without the "
      "sub-blocks in which one of the comparison's MTP arms holds a repeated response; each ratio by kind; "
      "acceptance by draft position; the responses under "
      "32 tokens; peak memory; clocks and power in decode windows; crashes by arm, class and server instance; and "
      "every Xid line.")
    p()
    p("**What the harness must do.** Beyond what Phase S's does:")
    p()
    p(f"- `D_RUN=v1` and `D_PILOT=load-v1` in `bench/run_d.sh`; the {len(ARMS) + len(AA_ARMS)} arms, a `-think0` arm "
      "with requests in flight and the control's `-aa` names among them; the schedule, checked against "
      "`analysis/v_predictions_output.md`, each record's block index its sub-block.")
    p(f"- The run reads `{PROMPTS}` and refuses any other sha256; the load pilot reads Phase H's file and refuses "
      "this phase's.")
    p("- `analysis/v_report.py`, whose committed report is byte for byte its output from the run's directory, with "
      "the families, the control and the decision as above.")
    p("- Tests over all the arms, and each new guard with a mutation in `tests/mutate.py` that the suite kills.")
    p()
    p("**Not in this phase.** Depths above 3; the earlier file; long prompts; numbers in flight other than two and "
      "four; one request in flight; sampling other than temperature 0; the power limit; the clock offsets; the "
      "quality of the responses, which is not graded.")
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------ the figures ----
def figures() -> dict:
    with redirect_stdout(io.StringIO()):
        session = QP.sessions()["s"]
    v: dict = {"prompts": prompts(), "squares": squares(), "schedule": schedule(), "session": session,
               "loops": loop_effects(), "hours": run_hours()}
    pairs = [(d, 0) for d in DEPTHS] + [(1, 2), (2, 3)]
    v["stand"] = {(a, b, c): stand_ins(a, b, c) for c in CONDITIONS for a, b in pairs}
    v["range"] = {k: S.interval_of(x, session) for k, x in v["stand"].items()}
    v["prob"] = {}
    for (a, b, c), x in v["stand"].items():
        if b == 0:
            v["prob"][(a, b, c)] = {"faster": p_above(x, session, E_LEVEL, 1.0),
                                    "eligible": p_above(x, session, E_LEVEL, WORTH_IT)}
        else:
            v["prob"][(a, b, c)] = {
                "shown": min(S.R.phi((math.log(NEAR) - R.tq(1 - (1 - N_LEVEL) / 2, y["df"]) * y["se_run"]
                                      - (math.log(y["g"]) + sign * (session + y["build"]))) / y["pred"])
                             for y in x for sign in (-1, 1)),
                "not shown": min(1 - R.phi((math.log(NEAR) - R.tq(1 - (1 - N_LEVEL) / 2, y["df"]) * y["se_run"]
                                            - (math.log(y["g"]) + sign * (session + y["build"]))) / y["pred"])
                                 for y in x for sign in (-1, 1))}
    sds = [s_flight(a, b, c)["sd"] for c in ("c2", "c4") for a, b in pairs]
    v["aa"] = {"sd_max": max(sds), "p": aa_probability(max(sds))}
    v["every"] = s_every_sub_block()
    v["floors"], v["errors"] = floors(), error_rates()
    # the planned distance from the estimate to an end of L's or U's interval, at the widest spread
    v["half"] = R.tq(1 - (1 - N_LEVEL) / 2, SUB_BLOCKS - 1) * v["aa"]["sd_max"] / math.sqrt(SUB_BLOCKS)
    # the probability that L or U is shown where its true ratio is 0.97, at that spread
    v["power3"] = R.phi((math.log(NEAR) - v["half"] - math.log(0.97)) / (v["aa"]["sd_max"] / math.sqrt(SUB_BLOCKS)))
    v["borne"] = {}
    for c in CONDITIONS:
        fail = (1 - v["prob"][(2, 0, c)]["eligible"]) + (1 - v["prob"][(1, 2, c)]["shown"]) \
            + (1 - v["prob"][(2, 3, c)]["not shown"])
        v["borne"][c] = 1 - fail
    return v


def report(v: dict) -> str:
    out = ["# Phase V: the figures its registration rests on", "",
           f"Printed by `python3 analysis/v_predictions.py`. Planning: {v['hours']:.1f} h of arm-runs and the gaps "
           f"between them; session allowance {100 * v['session']:.2f} %.", "",
           "## Repeated responses in flight (Phases S, R and P; MTP arms)", ""]
    lo = v["loops"]
    out += [f"- A looped request decodes {100 * lo['faster']:+.1f} % against the same prompt's other requests in "
            f"the same run and arm ({lo['requests']} requests), and holds {100 * lo['share']:.1f} % of its arm-run's "
            "tokens.",
            f"- An arm-run with a loop differs from the same arm's arm-runs without one by {100 * lo['shift']:+.2f} % "
            f"({lo['arm_runs']} arm-runs).",
            f"- Over Phase S's {lo['gaps']} comparisons in flight, every sub-block against the sub-blocks without a "
            f"loop differ by {100 * lo['gap_mean']:+.2f} % on average, {100 * lo['gap_max']:.2f} % at most.", "",
            "## The control", "",
            f"Its sub-blocks' log ratios are taken to spread as the widest comparison's in Phase S "
            f"({100 * v['aa']['sd_max']:.2f} %): it holds with probability {v['aa']['p']:.3f}.", "",
            "## Comparisons", "",
            "| comparison | condition | stand-ins | range | probability |", "|---|---|---|---|---|"]
    names = {(1, 0): "E, depth 1", (2, 0): "E, depth 2", (3, 0): "E, depth 3", (1, 2): "L", (2, 3): "U"}
    for (a, b, c), x in v["stand"].items():
        p = v["prob"][(a, b, c)]
        text = ", ".join(f"{k} {p[k]:.2f}" for k in p)
        stand = "; ".join(f"{y['name']} {y['g']:.3f}" for y in x)
        r = v["range"][(a, b, c)]
        out.append(f"| {names[(a, b)]} | {COND_TEXT[c]} | {stand} | {r['lo']:.2f} to {r['hi']:.2f} | {text} |")
    out += ["", "## Levels and floors", "",
            f"- E: {100 * E_LEVEL:.2f} % two-sided; L and U: {100 * (1 - (1 - N_LEVEL) / 2):.2f} % one-sided, the "
            f"ends of the two-sided {100 * N_LEVEL:.2f} % interval. Margins: {NEAR} and {WORTH_IT}; the control's "
            f"band {AA_BAND[0]} to {AA_BAND[1]}.",
            f"- A range is exp(ln g +- ({RANGE_Z} sd + allowances)); a direction is predicted at probability "
            f"{VERDICT_P} or more.",
            "- Load pilot floors: " + ", ".join(f"{v['floors'][d]:.3f} at depth {d}" for d in DEPTHS) + ".",
            f"- Error rates at the nominal levels: at most {100 * v['errors']['condition']:.3f} % a condition and "
            f"{100 * v['errors']['all']:.1f} % over the four."]
    out += ["", "## Precision", "",
            f"- The end of L's or U's interval lies about {100 * v['half']:.2f} % from its estimate at the widest "
            f"spread; a true ratio of 0.97 is shown with probability {v['power3']:.2f}."]
    out += ["", "## Depth 2 borne out", ""]
    out += [f"- {COND_TEXT[c]}: at least {v['borne'][c]:.2f} (union bound)." for c in CONDITIONS]
    out += ["", "## Phase S's judged run with every sub-block kept (description)", ""]
    out += [f"- {COND_TEXT[c]}: its rule would give depth {v['every'][c]}." for c in ("c2", "c4")]
    out += ["", "## Predictions", ""]
    out += [f"{i + 1}. {x}" for i, x in enumerate(predictions(v))]
    out += ["", "## Schedule", "", "| super-block | condition | sub-block | arms, in order |", "|---|---|---|---|"]
    out += [f"| {x['super']} | {x['cond']} | {x['sub']} | {', '.join(x['arms'])} |" for x in v["schedule"]]
    return "\n".join(out) + "\n"


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if args == ["--section"]:
        sys.stdout.write(section(figures()))
    elif not args:
        sys.stdout.write(report(figures()))
    else:
        print("usage: python3 analysis/v_predictions.py [--section]", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
