"""Phase Q's planning figures, from the probe's summary and Phase N's, P's and I's records
(~/qwen4-design/phase_q_memo.md, sections 4 to 8).

    python3 analysis/q_predictions.py --probe DIR             every registered number, labelled
    python3 analysis/q_predictions.py --probe DIR --section   the registration's section whole
    ... --fixture                                            read a test fixture too (tests alone)

DIR is a probe directory bench/q_probe.py wrote: its summary.json is read only if its sha256 is
the one summary.sha256 gives, and the section names both. Every number the section quotes is
one this script prints on a labelled line (the census in tests/test_q_predictions.py); none is
typed.

What it prints:
- the session allowance s, from Phase N's and Phase P's depth-2 gains on identical text, and
  Phase N's block terms;
- for each comparison of families G, R and D: the probe's centre, its within-seed variance, the
  variance's upper limits (the lower-tail chi-square and the bootstrap), the run's standard
  error at the variance and at the larger limit, and for G the range;
- the probability of each verdict at both ends of each range and at both variances, under a
  normal approximation, and the predictions the 0.8 rule allows;
- Holm's specification for family R;
- the time formula's terms, each design's run time and the cascade's choice;
- the pilot's acceptance floors;
- the schedule (the runner's Williams square, shuffled with the seed).

Python 3 standard library only.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import random
import statistics as st
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import a_report as A  # noqa: E402
import g_predictions as GP  # noqa: E402
import n_predictions as NPRED  # noqa: E402
import p_predictions as PPRED  # noqa: E402

_spec = importlib.util.spec_from_file_location("q_probe_for_predictions", ROOT / "bench" / "q_probe.py")
QP = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(QP)  # type: ignore[union-attr]

RUN_N = ROOT / "results" / "n1_20261216_103002"
RUN_P = ROOT / "results" / "p1_20261218_092059"
HEADING = "## Phase Q: MTP at the file's default sampling, on Phase N's build"
SEED = 20261230
N_BLOCKS, P_BLOCKS = 6, 8

# the eight arms (memo, section 4), each with its probe type and Phase N's arm for the time formula
ARMS = (("baseline-u4897f07-mtp1207-t1", "base"), ("baseline-u4897f07-mtp1207-t1-s43", "base_s43"),
        ("spec-mtpe-n1-u4897f07-mtp1207-t1", "n1"), ("spec-mtpe-n2-u4897f07-mtp1207-t1", "n2"),
        ("spec-mtpe-n3-u4897f07-mtp1207-t1", "n3"), ("spec-mtpe-n2-u4897f07-mtp1207-t1-prob", "n2p"),
        ("spec-mtpe-n3-u4897f07-mtp1207-t1-prob", "n3p"), ("spec-mtpe-n2-u4897f07-mtp1207", "n2t0"))
FALLBACK_DROP = ("spec-mtpe-n3-u4897f07-mtp1207-t1-prob", "spec-mtpe-n2-u4897f07-mtp1207")
BLOCKS, FALLBACK_BLOCKS = 8, 6
LIMIT_H = 10.0
PROMPTS = 100
ALPHA = 0.05
G_LEVEL = 1 - ALPHA / 5              # five comparisons
D_LEVEL = 1 - ALPHA / 2              # two comparisons; D1 alone under the fallback at 1 - ALPHA
D_LEVEL_FALLBACK = 1 - ALPHA       # D1 alone, under the 6-arm fallback
R_ALPHA = 0.025                      # Holm, one-sided, family-wise
R_M, R_M_FALLBACK = 4, 3
MARGIN = 1 / 0.98                    # N's: depth 2's upper bound against the reference below 0.98
ELIGIBLE = 1.01
KN2_LEVEL = 0.99
RANGE_Z = 1.96
VERDICT_P = 0.8
FLOOR_SHARE = 0.5
G_PAIRS = (("G1", "n1/base"), ("G2", "n2/base"), ("G3", "n3/base"), ("G4", "n2p/base"), ("G5", "n3p/base"))
R_PAIRS = (("R1", "n1/n2"), ("R2", "n3/n2"), ("R3", "n2p/n2"), ("R4", "n3p/n2"))
D_PAIRS = (("D1", "n2p/n2"), ("D2", "n3p/n3"))
MTP_TYPES = ("n1", "n2", "n3", "n2p", "n3p")


class Refused(Exception):
    pass


# ------------------------------------------------------------------ the probe ----
def read_probe(d: Path, fixture_ok: bool = False) -> tuple[dict, str]:
    """summary.json, read only if its sha256 is summary.sha256's. A test fixture, a summary with a `fixture`
    field or one under tests/, is refused unless `fixture_ok` (the tests' `--fixture`): a synthetic section
    can never be printed as the registration's."""
    sf, ss = d / "summary.json", d / "summary.sha256"
    if not sf.exists() or not ss.exists():
        raise Refused(f"{d} holds no summary.json and summary.sha256: no probe has run")
    want = ss.read_text().split()[0]
    got = hashlib.sha256(sf.read_bytes()).hexdigest()
    if got != want:
        raise Refused(f"{sf} has sha256 {got}, not summary.sha256's {want}")
    summary = json.loads(sf.read_text())
    if not fixture_ok:
        if "fixture" in summary:
            raise Refused(f"{sf} is a test fixture (its `fixture` field), not a probe's summary")
        if d.resolve().is_relative_to((ROOT / "tests").resolve()):
            raise Refused(f"{d} is under tests/: a fixture, not a probe's directory")
    return summary, got


# ------------------------------------------------------------------ Phase N and P ----
def rows(run: Path, arm: str, blocks: int) -> list[dict]:
    out = []
    for b in range(blocks):
        d = json.loads((run / "sq1" / f"{arm}__rep{b}.json").read_text(encoding="utf-8"))
        for r in d["rows"]:
            out.append(dict(r, block=b))
    return out


def ok(r: dict) -> bool:
    """Phase A's 32-token and ending rule."""
    return (r.get("predicted_n") or 0) >= 32 and r.get("finish_reason") in ("length", "stop") and r.get("predicted_ms")


def lr(r: dict) -> float:
    return math.log(r["predicted_n"] / r["predicted_ms"])


def two_term(a_rows: list[dict], b_rows: list[dict], gone: set) -> dict:
    """Phase H's estimator, a over b: the per-prompt log ratio averaged over blocks, then over
    prompts, with Phase A's prompt and block terms (a_report.combined)."""
    ka = {(r["tag"], r["block"]): r for r in a_rows}
    kb = {(r["tag"], r["block"]): r for r in b_rows}
    per: dict = {}
    for k, ra in ka.items():
        if k in kb and k[0] not in gone:
            per.setdefault(k[0], {})[k[1]] = lr(ra) - lr(kb[k])
    tags = sorted(per)
    blocks = sorted({b for t in tags for b in per[t]})
    pp = [st.mean(per[t].values()) for t in tags]
    pb = [st.mean([per[t][b] for t in tags if b in per[t]]) for b in blocks]
    m, se, df = A.combined(pp, pb)
    return {"m": m, "se": se, "df": df, "vp": st.variance(pp) / len(pp), "vb": st.variance(pb) / len(pb),
            "prompts": len(tags), "blocks": len(blocks)}


def left_out(groups: list[list[dict]]) -> set:
    return {r["tag"] for g in groups for r in g if not ok(r)}


def sessions() -> dict:
    """Phase N's and Phase P's depth-2 gains (P's T2: its four one-in-flight arms' left-out rule),
    Phase N's block terms for an MTP arm against the baseline and for two MTP arms, and se_N."""
    base, n2, n3 = (rows(RUN_N, a, N_BLOCKS) for a in ("baseline-u4897f07-mtp1207", "spec-mtpe-n2-u4897f07-mtp1207",
                                                       "spec-mtpe-n3-u4897f07-mtp1207"))
    gn = left_out([base, n2, n3])
    en = two_term(n2, base, gn)
    e23 = two_term(n2, n3, gn)
    pa = [rows(RUN_P, a, P_BLOCKS) for a in ("baseline-u4897f07-mtp1207", "spec-mtpe-n2-u4897f07-mtp1207",
                                             "baseline-u4897f07-mtp1207-think0", "spec-mtpe-n2-u4897f07-mtp1207-think0")]
    ep = two_term(pa[1], pa[0], left_out(pa))
    return {"n_gain": math.exp(en["m"]), "p_gain": math.exp(ep["m"]), "se_n": en["se"],
            # used as printed: rounded half up to four decimals, the value the section gives
            "s": float(Decimal(repr(abs(en["m"] - ep["m"]))).quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP)),
            "s_unrounded": abs(en["m"] - ep["m"]), "vb_mtp_base": en["vb"], "vb_mtp_mtp": e23["vb"],
            "p_prompts": ep["prompts"]}


GAP_DEF = ("the time from one arm-run's last answer to the next arm-run's first request (the server's stop, the "
           "next one's start and load, its warm-up), over Phase P's consecutive pairs whose second arm-run is one "
           "request in flight: Phase Q's build, file, runner and host, a Qwen4 server after a Qwen4 server, one "
           "warm-up request")


def arm_runs(run: Path) -> list[dict]:
    """Every arm-run of a run on the wall clock: its arm, its first request's start and its last answer."""
    out = []
    for f in sorted((run / "sq1").glob("*__rep*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        if not isinstance(d, dict) or not d.get("rows"):
            continue
        off = d["servers"][0]["wall_offset"]
        out.append({"arm": f.name.split("__rep")[0], "start": min(r["t_start"] for r in d["rows"]) + off,
                    "end": max(r["t_end"] for r in d["rows"]) + off})
    return sorted(out, key=lambda r: r["start"])


def run_gaps() -> dict[str, list[float]]:
    """The gap between consecutive arm-runs under three definitions: Phase P's pairs into a one-in-flight
    arm-run (the one the time formula uses), Phase N's Qwen4-to-Qwen4 pairs (Phase P's registration's 17.7 s,
    `analysis/p_predictions.py`), and every pair of Phase N, Qwen3.6's servers included (revision 3's
    14.3 s, a basis that mixed in another model's faster starts)."""
    def pairs(rs, keep):
        return [b["start"] - a["end"] for a, b in zip(rs, rs[1:]) if keep(a["arm"], b["arm"])]
    n, p = arm_runs(RUN_N), arm_runs(RUN_P)

    def q4(a):
        return a.endswith("-mtp1207")
    return {"p_next_one_in_flight": pairs(p, lambda a, b: not b.endswith(("-c2", "-c4"))),
            "n_qwen4_to_qwen4": pairs(n, lambda a, b: q4(a) and q4(b)),
            "n_every_pair": pairs(n, lambda a, b: True)}


def p_check() -> dict:
    """The formula's form held to Phase P's own square: its arm-runs' summed spans plus one gap an arm-run,
    against the square's time from its first request to its last answer."""
    rs = arm_runs(RUN_P)
    actual = rs[-1]["end"] - rs[0]["start"]
    spans = sum(r["end"] - r["start"] for r in rs)
    g = [b["start"] - a["end"] for a, b in zip(rs, rs[1:])]
    return {"actual_h": actual / 3600, "formula_h": (spans + len(rs) * st.fmean(g)) / 3600,
            "rest_per_block_min": (actual - spans) / P_BLOCKS / 60, "arm_runs": len(rs)}


def times() -> dict:
    """Phase N's arm-run times (first request's start to last answer, mean over blocks) and summed
    decode times, its gap between arm-runs, and Phase I's depth-1 arm-run over its baseline's."""
    out = {"T": {}, "D": {}}
    for k, a in (("base", "baseline-u4897f07-mtp1207"), ("n2", "spec-mtpe-n2-u4897f07-mtp1207"),
                 ("n3", "spec-mtpe-n3-u4897f07-mtp1207")):
        ts, ds = [], []
        for b in range(N_BLOCKS):
            d = json.loads((RUN_N / "sq1" / f"{a}__rep{b}.json").read_text(encoding="utf-8"))
            s0, s1 = min(r["t_start"] for r in d["rows"]), max(r["t_end"] for r in d["rows"])
            ts.append((s1 - s0) / 60)
            ds.append(sum(r["predicted_ms"] for r in d["rows"]) / 60000)
        out["T"][k], out["D"][k] = st.fmean(ts), st.fmean(ds)
    gaps = run_gaps()
    out["gap_def"] = GAP_DEF
    out["gap_s"] = st.fmean(gaps["p_next_one_in_flight"])
    out["gap_alternatives"] = {k: (st.fmean(v), len(v)) for k, v in gaps.items()}
    out["p_check"] = p_check()
    return out


# ------------------------------------------------------------------ the figures ----
def phi(x: float) -> float:
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def z_of(level: float) -> float:
    """The two-sided normal quantile of `level`."""
    lo, hi = 0.0, 10.0
    for _ in range(200):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if 2 * phi(mid) - 1 < level else (lo, mid)
    return (lo + hi) / 2


def p_above(g: float, se: float, thr: float, z: float) -> float:
    """The probability that an estimate drawn around ln g with se has its lower bound (z se below)
    above ln thr."""
    return phi((math.log(g) - math.log(thr) - z * se) / se)


def p_below(g: float, se: float, thr: float, z: float) -> float:
    return phi((math.log(thr) - math.log(g) - z * se) / se)


def round2(x: float) -> Decimal:
    return Decimal(str(x)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


def comparison(v: dict, vb: float, s: float | None) -> dict:
    """One comparison's figures from the probe's variance block and N's block term."""
    s2 = v["within_seed_var"]
    s2u = max(v["ucl_chi2"], v["ucl_bootstrap"])
    se_run = math.sqrt(s2 / PROMPTS + vb)
    se_run_u = math.sqrt(s2u / PROMPTS + vb)
    out = {"centre": math.exp(v["mean_log_ratio"]), "s2": s2, "s2_ucl_chi2": v["ucl_chi2"],
           "s2_ucl_boot": v["ucl_bootstrap"], "s2_max": s2u, "se_probe": v["se_probe"],
           "se_run": se_run, "se_run_ucl": se_run_u, "n_prompts": v["n_prompts"], "seeds": v["seeds"],
           "s2_between": v.get("between_seed_var")}
    if s is not None:
        w = RANGE_Z * math.sqrt(v["se_probe"] ** 2 + se_run ** 2) + s
        out["lo"], out["hi"] = math.exp(v["mean_log_ratio"] - w), math.exp(v["mean_log_ratio"] + w)
    return out


def design_of(choice: tuple) -> str | None:
    """8x8, 8x6 or 6x6 from the cascade's choice, None for a revision."""
    return {("8 arms", BLOCKS): "8x8", ("8 arms", FALLBACK_BLOCKS): "8x6",
            ("6 arms", FALLBACK_BLOCKS): "6x6"}.get(tuple(choice))


END_NAMES = ("lo_se_run", "lo_se_run_ucl", "hi_se_run", "hi_se_run_ucl")


def ends(c: dict) -> list[tuple[float, float]]:
    """(an end of the range, a standard error) at both ends and at both variances: where a prediction's
    probability is read (memo, section 7)."""
    return [(c[e], c[w]) for e in ("lo", "hi") for w in ("se_run", "se_run_ucl")]


def figures(summary: dict, ses: dict, tm: dict) -> dict:
    """Every planning figure, for the design the cascade chooses: under 6x6 the fallback's comparisons alone
    (G5, R4 and D2 dropped with arms 7 and 8), Holm's m 3 and D1 at the fallback's level. Every probability of a
    prediction is read at both ends of its range and at both variances, and a prediction made only when the
    least of them is at least 0.8."""
    var = summary["C"]["variance"]
    for name in [p for _, p in G_PAIRS + R_PAIRS + D_PAIRS]:
        if not var.get(name):
            raise Refused(f"the probe's summary has no variance for {name}")
    tp = time_plan(summary, tm)
    design = design_of(tp["choice"])
    fb = design == "6x6"
    g_pairs = G_PAIRS[:4] if fb else G_PAIRS
    r_pairs = R_PAIRS[:3] if fb else R_PAIRS
    d_pairs = D_PAIRS[:1] if fb else D_PAIRS
    m = R_M_FALLBACK if fb else R_M
    d_level = D_LEVEL_FALLBACK if fb else D_LEVEL
    zg, zd = z_of(G_LEVEL), z_of(d_level)
    za, zm = z_of(1 - 2 * R_ALPHA), z_of(1 - 2 * R_ALPHA / m)
    out: dict = {"G": {}, "R": {}, "D": {}, "design": design, "R_m": m, "D_level": d_level}
    for lab, name in g_pairs:
        c = comparison(var[name], ses["vb_mtp_base"], ses["s"])
        c["p_faster"] = {f"{end}_{which}": p_above(c[end], c[which], ELIGIBLE, zg)
                         for end in ("lo", "hi") for which in ("se_run", "se_run_ucl")}
        c["predicted_faster"] = min(c["p_faster"].values()) >= VERDICT_P
        c["half_width"] = {w: zg * c[w] for w in ("se_run", "se_run_ucl")}
        out["G"][lab] = dict(c, pair=name)
    for lab, name in r_pairs:
        c = comparison(var[name], ses["vb_mtp_mtp"], ses["s"])
        c["p_reject_each"] = [p_above(x, se, MARGIN, za) for x, se in ends(c)]
        c["p_reject_alpha"] = max(c["p_reject_each"])
        c["p_reject_first"] = min(p_above(x, se, MARGIN, zm) for x, se in ends(c))
        c["half_width"] = {w: za * c[w] for w in ("se_run", "se_run_ucl")}
        out["R"][lab] = dict(c, pair=name)
    tot = sum(c["p_reject_alpha"] for c in out["R"].values())
    out["R_any_reject_bound"] = tot
    # depth 2 greedy stays: no rejection (Bonferroni's bound on any, at the unadjusted level, the largest
    # probability over the ends and variances) and depth 2 eligible in G, each with probability 0.8 or more
    stays = tot <= 1 - VERDICT_P and out["G"]["G2"]["predicted_faster"]
    out["setting_predicted"] = "depth 2 greedy stays" if stays else None
    for lab, name in d_pairs:
        c = comparison(var[name], ses["vb_mtp_mtp"], ses["s"])
        c["p_faster_each"] = [p_above(x, se, 1.0, zd) for x, se in ends(c)]
        c["p_slower_each"] = [p_below(x, se, 1.0, zd) for x, se in ends(c)]
        c["p_faster"], c["p_slower"] = min(c["p_faster_each"]), min(c["p_slower_each"])
        c["predicted"] = ("faster" if c["p_faster"] >= VERDICT_P else
                          "slower" if c["p_slower"] >= VERDICT_P else None)
        c["half_width"] = {w: zd * c[w] for w in ("se_run", "se_run_ucl")}
        out["D"][lab] = dict(c, pair=name)
    aa = summary["C"]["kn_aa"]
    s2a = max(aa["within_seed_var"], aa["ucl_chi2"], aa["ucl_bootstrap"])
    out["KN2_half_width"] = A.t_quantile(1 - (1 - KN2_LEVEL) / 2, PROMPTS - 1) * math.sqrt(
        s2a / PROMPTS + ses["vb_mtp_base"])
    out["floors"] = {t: FLOOR_SHARE * summary["C"]["types"][t]["acceptance"] for t in MTP_TYPES}
    out["n8_floor"] = PPRED.n_pilot_acceptance()["floor"]
    out["time"] = tp
    out["gap"] = {"def": tm["gap_def"], "alt": tm["gap_alternatives"], "check": tm["p_check"]}
    return out


def time_plan(summary: dict, tm: dict) -> dict:
    """Section 8's formula: each arm's time is Phase N's for its reference arm with the decode part
    scaled by the probe's decode time against N's on the same 20 prompts (rho)."""
    rho = {t: summary["C"]["types"][t]["rho"] for t in ("base", "n1", "n2", "n3", "n2p", "n3p")}
    rho["base_s43"], rho["n2t0"] = rho["base"], 1.0
    arm_min = {}
    for arm, typ in ARMS:
        ref = QP.N_REF[typ]
        arm_min[arm] = tm["T"][ref] - tm["D"][ref] + tm["D"][ref] * rho[typ]
    gap = tm["gap_s"] / 60

    def run_h(arms, blocks):
        return blocks * (sum(arm_min[a] for a in arms) + len(arms) * gap) / 60
    full = [a for a, _ in ARMS]
    six = [a for a in full if a not in FALLBACK_DROP]
    d = {"8x8": run_h(full, BLOCKS), "8x6": run_h(full, FALLBACK_BLOCKS), "6x6": run_h(six, FALLBACK_BLOCKS)}
    if d["8x8"] <= LIMIT_H:
        choice = ("8 arms", BLOCKS)
    elif d["8x6"] <= LIMIT_H:
        choice = ("8 arms", FALLBACK_BLOCKS)
    elif d["6x6"] <= LIMIT_H:
        choice = ("6 arms", FALLBACK_BLOCKS)
    else:
        choice = ("revise", None)
    return {"rho": rho, "arm_min": arm_min, "gap_min": gap, "run_h": d, "choice": choice}


def schedule(arms: list[str]) -> list[list[str]]:
    rws = [[arms[i] for i in r] for r in GP.williams(len(arms))]
    random.Random(SEED).shuffle(rws)
    return rws


# ------------------------------------------------------------------ output ----
def labelled(v: dict, ses: dict, probe_sha: str) -> list[str]:
    """Every number, one labelled line each: the census reads the section's against these."""
    L = [f"probe summary sha256: {probe_sha}",
         f"session N depth-2 gain: {ses['n_gain']:.4f}", f"session P depth-2 gain: {ses['p_gain']:.4f}",
         f"session allowance s: {ses['s']:.4f}", f"session allowance s, unrounded: {ses['s_unrounded']:.6f}",
         f"se_N: {ses['se_n']:.5f}",
         f"N block term, MTP against baseline: {ses['vb_mtp_base']:.3g}",
         f"N block term, MTP against MTP: {ses['vb_mtp_mtp']:.3g}"]
    for fam in ("G", "R", "D"):
        for lab, c in v[fam].items():
            L += [f"{lab} pair: {c['pair']}", f"{lab} centre: {c['centre']:.4f}", f"{lab} sigma2: {c['s2']:.6f}",
                  f"{lab} sigma2 UCL chi2: {c['s2_ucl_chi2']:.6f}", f"{lab} sigma2 UCL bootstrap: {c['s2_ucl_boot']:.6f}",
                  f"{lab} se_probe: {c['se_probe']:.5f}", f"{lab} se_run: {c['se_run']:.5f}",
                  f"{lab} se_run at the UCL: {c['se_run_ucl']:.5f}",
                  f"{lab} between-seed component: "
                  + ("none (one seed)" if c.get("s2_between") is None else f"{c['s2_between']:.6f}"),
                  f"{lab} half-width at its level: {c['half_width']['se_run']:.5f}, at the UCL "
                  f"{c['half_width']['se_run_ucl']:.5f}"]
            if fam == "G":
                L += [f"{lab} range: {c['lo']:.4f} to {c['hi']:.4f}",
                      f"{lab} range rounded: {round2(c['lo'])} to {round2(c['hi'])}",
                      *[f"{lab} probability of faster, {k}: {p:.3f}" for k, p in c["p_faster"].items()],
                      f"{lab} lowest probability of faster: {min(c['p_faster'].values()):.3f}",
                      f"{lab} direction predicted: {'yes' if c['predicted_faster'] else 'no'}"]
            if fam == "R":
                L += [f"{lab} range: {c['lo']:.4f} to {c['hi']:.4f}",
                      *[f"{lab} probability shown more than 2 % faster at alpha, {e}: {p:.3f}"
                        for e, p in zip(END_NAMES, c["p_reject_each"])],
                      f"{lab} probability shown more than 2 % faster at alpha: {c['p_reject_alpha']:.3f}",
                      f"{lab} probability at Holm's first step: {c['p_reject_first']:.3f}"]
            if fam == "D":
                L += [f"{lab} range: {c['lo']:.4f} to {c['hi']:.4f}",
                      *[f"{lab} probability faster, {e}: {p:.3f}" for e, p in zip(END_NAMES, c["p_faster_each"])],
                      *[f"{lab} probability slower, {e}: {p:.3f}" for e, p in zip(END_NAMES, c["p_slower_each"])],
                      f"{lab} probability faster: {c['p_faster']:.3f}", f"{lab} probability slower: {c['p_slower']:.3f}",
                      f"{lab} direction predicted: {c['predicted'] or 'none'}"]
    L += [f"R bound on any rejection: {v['R_any_reject_bound']:.3f}",
          f"setting predicted: {v['setting_predicted'] or 'not predicted'}",
          f"KN2 half-width on the log scale: {v['KN2_half_width']:.4f}"]
    L += [f"pilot floor {t}: {f:.3f}" for t, f in v["floors"].items()]
    L += [f"pilot floor n2t0, Phase N's at depth 2: {v['n8_floor']}",
          "crash rule: one-sided exact binomial at 0.05"]
    tp = v["time"]
    L += [f"rho {t}: {r:.4f}" for t, r in tp["rho"].items()]
    L += [f"arm-run minutes {a}: {m:.2f}" for a, m in tp["arm_min"].items()]
    L += [f"gap minutes: {tp['gap_min']:.3f}", f"gap definition: {v['gap']['def']}"]
    for k, (m, n) in v['gap']['alt'].items():
        L.append(f"gap seconds, {k}: {m:.2f} over {n} pairs")
    pc = v['gap']['check']
    L += [f"P's square from its records: {pc['actual_h']:.3f} h; by the formula's form: {pc['formula_h']:.3f} h; "
          f"rest of a block: {pc['rest_per_block_min']:.2f} min"]
    L += [f"run hours {k}: {h:.2f}" for k, h in tp["run_h"].items()]
    L += [f"design: {tp['choice'][0]}" + (f", {tp['choice'][1]} blocks" if tp["choice"][1] else "")]
    L += [f"Holm: alpha {R_ALPHA}, m {R_M} ({R_M_FALLBACK} under the fallback), margin {MARGIN:.6f}",
          "margin: 1/0.98, N's depth rule", f"limit hours: {LIMIT_H:.1f}",
          f"sampling at temperature {QP.T1['temperature']}: top_k {QP.T1['top_k']}, top_p {QP.T1['top_p']}, "
          f"min_p {QP.T1['min_p']}", f"verdict probability: {VERDICT_P}",
          f"levels: G {G_LEVEL}, D {D_LEVEL} ({D_LEVEL_FALLBACK} under the fallback), KN2 {KN2_LEVEL}, "
          f"eligibility {ELIGIBLE}, range z {RANGE_Z}"]
    return L


# the probe's part B (#34210): each arm type read, and its three comparisons against "warm-up, i-1, i"
B_ARMS = {"n2p": "with probabilistic drafts at depth 2", "n2": "with greedy drafts at depth 2 and temperature 1.0",
          "n2t0": "at depth 2 and temperature 0"}
B_READ = ("cold_equals_warm", "different_predecessor_equals_same", "file_order_equals_warmup_then_predecessor")


def run_prompts() -> list[str]:
    """The run's prompts, Phase H's, by tag."""
    return [json.loads(x)["tag"] for x in (ROOT / NPRED.PROMPTS).read_text(encoding="utf-8").splitlines() if x.strip()]


def read_requests(d: Path) -> tuple[list[dict], str]:
    """The probe's requests.jsonl, a row a request, and the file's sha256."""
    f = d / "requests.jsonl"
    if not f.is_file():
        raise Refused(f"{d} holds no requests.jsonl")
    raw = f.read_bytes()
    return [json.loads(x) for x in raw.decode("utf-8").splitlines() if x.strip()], hashlib.sha256(raw).hexdigest()


def _request(rows: list[dict], server: str, role: str, tag: str | None = None) -> dict:
    got = [r for r in rows if r.get("server") == server and r.get("role") == role and tag in (None, r.get("tag"))]
    if len(got) != 1 or not got[0].get("text_sha256") \
            or not all(isinstance(got[0].get(k), int) for k in ("draft_n", "draft_n_accepted")):
        raise Refused(f"the probe's requests lack one {role} request on {server}" + (f" for {tag}" if tag else ""))
    return got[0]


def _drafts(r: dict) -> tuple[int, int]:
    return r["draft_n"], r["draft_n_accepted"]


def predecessor_readings(b: dict, rows: list[dict]) -> dict:
    """Counts from the probe's part B: the known positive's prompts whose text, and whose draft counts, differed;
    the same-predecessor pairs that agreed; and for each arm type the prompts whose text, and whose draft counts,
    differed in each comparison. The texts are held to the summary's readings. A reading the probe could not make
    (null), or a request it does not hold, stops the script."""
    kp = list(b["kp_cold_warm"].values())
    kn = list(b["kn_same_predecessor"].values())
    if not kp or not kn or any(x is None for x in kp + kn):
        raise Refused("the probe's part B lacks its known positive or negative")
    if b["informative"] is not any(kp):
        raise Refused("the probe's part B says otherwise than its known positive")
    other = "the probe's requests say otherwise than its part B"
    kp_counts = 0
    for t, differed in b["kp_cold_warm"].items():
        cold, warm = _request(rows, f"BK-cold-{t}", "measured", t), _request(rows, f"BK-warm-{t}", "measured", t)
        if (cold["text_sha256"] != warm["text_sha256"]) is not differed:
            raise Refused(f"{other}: the known positive on {t}")
        kp_counts += _drafts(cold) != _drafts(warm)
    kn_counts = 0
    for server, same in b["kn_same_predecessor"].items():
        twin, t = server.replace("B2a-", "B2b-", 1), server.split("-", 2)[2]
        pred = _request(rows, server, "predecessor")
        pairs = [(pred, _request(rows, twin, "predecessor", pred["tag"])),
                 (_request(rows, server, "measured", t), _request(rows, twin, "measured", t))]
        if all(x["text_sha256"] == y["text_sha256"] for x, y in pairs) is not same:
            raise Refused(f"{other}: the same predecessor twice on {server}")
        kn_counts += all(_drafts(x) == _drafts(y) for x, y in pairs)
    differ, drafts, of = {}, {}, set()
    for arm in B_ARMS:
        got = {k.split("/", 1)[1]: v for k, v in b["readings"].items() if k.split("/")[0] == arm}
        if not got or any(x[c] is None for x in got.values() for c in B_READ):
            raise Refused(f"the probe's part B lacks a reading of {arm}")
        differ[arm] = [sum(not x[c] for x in got.values()) for c in B_READ]
        drafts[arm] = [0] * len(B_READ)
        of.add(len(got))
        for t, x in got.items():
            ref = _request(rows, f"B2a-{arm}-{t}", "measured", t)
            others = (_request(rows, f"B1-{arm}-{t}", "measured", t), _request(rows, f"B3-{arm}-{t}", "measured", t),
                      _request(rows, f"B4-{arm}", "measured", t))
            for i, (c, o) in enumerate(zip(B_READ, others)):
                if (o["text_sha256"] == ref["text_sha256"]) is not x[c]:
                    raise Refused(f"{other}: {c} of {arm} on {t}")
                drafts[arm][i] += _drafts(o) != _drafts(ref)
    if of != {len(kp)}:
        raise Refused("the probe's part B reads other prompts than its known positive")
    return {"kp": sum(kp), "kp_counts": kp_counts, "prompts": len(kp), "kn": sum(kn), "kn_counts": kn_counts,
            "kn_of": len(kn), "differ": differ, "drafts": drafts}


def predecessor_lines(r: dict) -> list[str]:
    """What predecessor_readings counts, for the output."""
    out = [f"part B known positive: text differed {r['kp']} of {r['prompts']}, draft counts {r['kp_counts']} of "
           f"{r['prompts']}", f"part B same predecessor twice: same text {r['kn']} of {r['kn_of']}, same draft counts "
                             f"{r['kn_counts']} of {r['kn_of']}"]
    out += [f"part B {a} (cold, other predecessor, file order): text differed {r['differ'][a]}, draft counts "
            f"{r['drafts'][a]}" for a in B_ARMS]
    return out


def predecessor_paragraph(r: dict) -> str:
    """What the registration says of #34210, from predecessor_readings."""
    n = r["prompts"]
    rule = (f"it differed on {r['kp']} of {n} prompts, so the probe can see a predecessor's effect"
            if r["kp"] else
            f"it differed on none of {n} prompts, so by the probe's rule, written before it ran, its readings of a "
            "predecessor's effect are reported as uninformative")
    each = "; ".join(f"{B_ARMS[a]}, in text {x[0]}, {x[1]} and {x[2]} and in counts {y[0]}, {y[1]} and {y[2]}"
                     for a, x, y in ((a, r["differ"][a], r["drafts"][a]) for a in B_ARMS))
    tail = "" if r["kp"] else " All of this is stated beside that rule, not under it."
    t1 = QP.T1
    return ("**A request's predecessor (#34210).** The probe's known positive for it, a cold server against a "
            "warmed one with greedy drafts at depth 2 and the issue's sampling parameters (temperature "
            f"{t1['temperature']}, top_k {t1['top_k']}, top_p {t1['top_p']}, seed 42, n_probs 1), with min_p, which it "
            f"does not name, at llama.cpp's {t1['min_p']}, "
            "was read on the "
            f"text: {rule}. Its draft counts (`draft_n` and `draft_n_accepted`) differed on {r['kp_counts']} of {n}. "
            f"The same predecessor twice gave the same text in {r['kn']} of {r['kn_of']} pairs and the same draft "
            f"counts in {r['kn_counts']}. Then each of {n} prompts, answered after the warm-up and the prompt before "
            "it in the file, was compared with itself answered on a cold server, after the warm-up and another prompt, "
            "and after the warm-up and every prompt before it. The number of prompts that differed, in that order, "
            f"was: {each}.{tail} In the run every prompt follows the same one "
            "in every block, the first the warm-up, so KN1 compares texts under one order. Every MTP arm's accepted "
            "drafts and rate, and any arm's text that depends on its predecessor, are for the file's order. A request "
            "sent again after a crash follows another order; it enters G, R and D, not KN1.")


def probe_known_negatives(summary: dict, rows: list[dict]) -> dict | None:
    """What the probe already saw of each known negative, on part of the run: part D's two fresh servers per arm
    type, part C's seed 43 against seed 42 without speculation, part E's texts at temperature 0 against Phase N's.
    None without parts D and E; a failure of any of them refuses, since the section's words say each held."""
    d, e, aa = summary.get("D"), summary.get("E"), summary["C"].get("kn_aa") or {}
    if not d or not e:
        return None
    prompts = {r["tag"] for r in rows if r.get("part") == "D" and r.get("role") == "measured"}
    if not (d["kn_reproducible"] and all(d["kn_reproducible"].values()) and prompts and aa.get("holds") is True
            and e["equal_to_n"] and not e["differ_from_n"] and not e.get("not_judged")):
        raise Refused("the probe's part C, D or E did not see its known negative hold")
    return {"types": len(d["kn_reproducible"]), "prompts": len(prompts), "aa": aa, "equal": len(e["equal_to_n"])}


def probe_kn_lines(k: dict) -> list[str]:
    aa = k["aa"]
    return [f"probe part D: {k['types']} arm types, {k['prompts']} prompts, same texts on two servers",
            f"probe KN2 contrast: {aa['ratio']:.4f} ({aa['lo']:.4f} to {aa['hi']:.4f}) on {aa['n']} prompts",
            f"probe part E: {k['equal']} of {k['equal']} texts equal Phase N's"]


# the probe's part C: the arm types at three seeds, and those at seed 42 alone
C_SEEDS = {"base": (42, 43, 44), "n2": (42, 43, 44), "n2p": (42, 43, 44), "n1": (42,), "n3": (42,), "n3p": (42,)}


def probe_coverage(rows: list[dict], prompts: list[str]) -> int:
    """How many prompts part C sent each of its servers. Refused when the probe sent a task prompt outside the
    run's, or part C's servers are not C_SEEDS' or did not send the same prompts."""
    outside = sorted({r["tag"] for r in rows if not r["tag"].startswith("__")} - set(prompts))
    if outside:
        raise Refused(f"the probe sent prompts outside the run's {len(prompts)}: {outside[:3]}")
    got: dict[str, set] = {}
    for r in rows:
        if r["server"].startswith("C-") and r["role"] == "measured":
            got.setdefault(r["server"], set()).add(r["tag"])
    want = {f"C-{t}-s{s}" for t, seeds in C_SEEDS.items() for s in seeds}
    if set(got) != want or len({frozenset(v) for v in got.values()}) != 1:
        raise Refused("the probe's part C is not the servers and seeds the registration names, on the same prompts")
    return len(next(iter(got.values())))


def section(v: dict, ses: dict, probe_sha: str, probe_dir: str, activity: str = "") -> str:
    """The registration's section. Every decimal in it is one `labelled` prints."""
    g, d, tp = v["G"], v["D"], v["time"]
    t1 = QP.T1
    choice = tp["choice"]
    design = (f"{choice[0]} in {choice[1]} blocks" if choice[1] else "a revision before registration")
    fb = v["design"] == "6x6"
    run_arms = [(a, t) for a, t in ARMS if not (fb and a in FALLBACK_DROP)]
    arms = "\n".join(f"{i}. `{a}`" for i, (a, _) in enumerate(run_arms, 1))
    square = {"8x8": "One 8 x 8 Williams square", "8x6": "The first six rows of one 8 x 8 Williams square (its "
              "position and carryover balance lost)", "6x6": "One 6 x 6 Williams square over the fallback's six "
              "arms"}.get(v["design"], "One 8 x 8 Williams square")
    P = []
    P.append(HEADING)
    rq = f" and its `requests.jsonl` (sha256 `{v['requests_sha']}`)" if v.get("requests_sha") else ""
    P.append("Registered before any Phase Q run or load pilot: none had taken place when this was first committed. "
             "Its probe had run (`bench/q_probe.py`), and every planning figure below is printed by "
             "`analysis/q_predictions.py` from the probe's `summary.json` "
             f"(sha256 `{probe_sha}`, in `{probe_dir}`){rq} and Phase N's and Phase P's committed records; "
             "`python3 analysis/q_predictions.py --probe <dir> --section` prints this section whole.")
    if v.get("probe_prompts"):
        kn = v.get("probe_kn")
        saw = ""
        if kn:
            aa = kn["aa"]
            saw = (f" It also saw each known negative hold on part of the run: part D gave the same texts on two fresh "
                   f"servers for each of {kn['types']} arm types on {kn['prompts']} prompts; part C's seed 43 against "
                   f"seed 42 without speculation, KN2's contrast, was {aa['ratio']:.4f} ({aa['lo']:.4f} to "
                   f"{aa['hi']:.4f}, 99 %) on {aa['n']} prompts; and in part E, at temperature 0, each of its "
                   f"{kn['equal']} texts equalled Phase N's.")
        P.append(f"**What the probe already measured.** Every task prompt it sent is one of the run's "
                 f"{PROMPTS}. Its part C sent {v['probe_prompts']} of them without speculation and at depth 2 "
                 "with either drafts at seeds 42, 43 and 44, and at depth 1 with greedy drafts and at depth 3 with "
                 "either at seed 42 alone, so the planning figures for depths 1 and 3 come from one seed." + saw)
    P.append("**Why.** Every phase so far that sent requests sent temperature 0. This file's GGUF sets the server's "
             "default sampling "
             f"to temperature {t1['temperature']}, top_k {t1['top_k']} and top_p {t1['top_p']}, and llama.cpp adds "
             f"min_p {t1['min_p']}: a request that names no sampling runs with them. This phase asks what MTP gains "
             "there, at which draft depth, and with which draft sampling.")
    P.append("**Questions.** On Phase N's build, file and argv, at stock clocks and 420 W, on Phase H's 100 prompts "
             "with responses of up to 2,048 tokens, streamed, one request at a time, thinking on, at the file's "
             "default sampling: (G) MTP at depths 1, 2 and 3 with greedy drafts and at depth"
             + (" 2" if fb else "s 2 and 3") + " with probabilistic drafts against no speculation; (R) whether "
             "another of them is more than 2 % faster than depth 2 with greedy drafts, the setting; (D) "
             "probabilistic against greedy drafts at depth" + (" 2." if fb else "s 2 and 3."))
    if fb:
        P.append("**Arms.** Six, in one invocation of the driver (the fallback: arm 7, depth 3 with probabilistic "
                 "drafts, and arm 8, depth 2 at temperature 0, dropped):\n\n" + arms + "\n\nEvery arm sends "
                 f"temperature {t1['temperature']}, top_k {t1['top_k']}, top_p {t1['top_p']}, min_p {t1['min_p']} and "
                 "seed 42 (arm 2 seed 43) in every request and the warm-up. A `-prob` arm differs from its greedy "
                 "partner only in `--spec-draft-sampling probabilistic`.")
    else:
        P.append("**Arms.** Eight, in one invocation of the driver:\n\n" + arms + "\n\nArms 1 to 7 send temperature "
                 f"{t1['temperature']}, top_k {t1['top_k']}, top_p {t1['top_p']}, min_p {t1['min_p']} and seed 42 "
                 "(arm 2 seed 43) in every request and the warm-up; arm 8 sends Phase N's body. A `-prob` arm "
                 "differs from its greedy partner only in `--spec-draft-sampling probabilistic`.")
    P.append(f"**Schedule.** {square}, the runner's rows shuffled with `random.Random({SEED})`. "
             f"The design is {design}, by the cascade fixed before the probe, the first of these three within the "
             f"limit being taken: 8 arms in 8 blocks would take "
             f"{tp['run_h']['8x8']:.2f} h, 8 arms in 6 blocks {tp['run_h']['8x6']:.2f} h, and 6 arms (arms 7 and 8 "
             f"dropped) in 6 blocks {tp['run_h']['6x6']:.2f} h, against a planning limit of {LIMIT_H:.1f} h. An "
             "overrunning run finishes, its retry rounds included.")
    last = 6 if fb else 7
    P.append("**Rules.** Phase I's crash classes and rule as Phase N applied them: each of arms 3 to "
             f"{last} is tested against arm 1 alone, by the one-sided exact binomial p of its share of the two arms' D "
             "and O crashes against its share of the prompt tokens the two sent, and fails below 0.05; an arm that fails "
             "is not judged, nor any comparison that uses it; arms "
             + ("1 and 2" if fb else "1, 2 and 8") + " have no such test, and their crashes are listed. Per-request "
             "resume and two retry rounds. A "
             f"request unanswered within {NPRED.HANG_S} s while its server lives is a hang. A request counts only when "
             "it passes Phase N's checks of its server and Phase I's checks of a streamed request, its `-lv 4` sampling "
             "line, which gives no seed, has its arm's temperature and, above 0, top_k, top_p and min_p, its row "
             "records its arm's body, its server's warm-up line gives the arm's sampling, and its server's `/props` "
             "gives the file's defaults with llama.cpp's other samplers off. A prompt is left out of every comparison "
             f"of G, R and D if any counted request of arms 1 to {last} fails Phase A's 32-token or ending rule, and "
             "out of KN2 if a counted request of arm 1 or arm 2 does. A comparison keeps a prompt with 5 of 8 blocks "
             "(4 of 6) in which both of its arms' requests counted, which is not Phase N's rule (three quarters of the "
             f"blocks, rounded up), and is judged when at most 10 of the {PROMPTS} prompts are not kept.")
    P.append("**Rates and estimates.** A request's rate is `predicted_n / predicted_ms` from its final `timings`, "
             "decode alone, as in Phase N. A comparison takes, for each prompt and block in which both of its arms' "
             "requests counted, the log ratio of the two rates; its estimate is the exponential of the mean over the "
             "prompts kept of each prompt's mean over those blocks; its standard error is from the variance of the "
             "prompt means and of the block means (Phase A's two terms), with Welch-Satterthwaite degrees of freedom; "
             f"and its interval is a two-sided t interval. Arms 1 and 3 to {last} send seed 42 with every prompt, so "
             "their blocks repeat the same draws: the intervals cover timing and prompts, not another seed.")
    P.append("**Known negatives.** KN1: within each arm, a prompt's texts across the blocks that enter it. A "
             "request does not enter it when it does not count, or is sent in a retry round, at a second attempt, on any "
             "server after its arm-run's first, or after a stream of its arm-run broke on a live server; the runner records each "
             "request's standing (`kn1_excluded`). An arm's prompt is judged when at least 5 of its 8 blocks (4 of 6) "
             "enter, and an arm with more than 10 prompts not judged is not judged. At most 1 % of the judged "
             f"arm-prompt pairs may differ, pooled over the arms of 1 to {6 if fb else 7} that KN1 can judge, an arm "
             "that failed the crash rule among them"
             + ("" if fb else " (arm 8, at temperature 0, has KN3 for its own check)") + ". A failure "
             "withholds every verdict; an arm that cannot be judged withholds itself and the comparisons that use it. "
             f"KN2: arm 2 against arm 1 at {KN2_LEVEL}, a closed interval that must contain 1; a failure, or KN2 not "
             "judged (arm 1 or arm 2 not judged leaves it so), withholds every verdict."
             + ("" if fb else " KN3: per prompt, arm 8's texts in the blocks where it counted (at least 5 of 8) "
                "against Phase N's depth-2 text of the prompt; a prompt with fewer such blocks, or whose Phase N texts "
                "differ across its six blocks, is not judged; KN3 holds when at least 99 % of the judged prompts have "
                "every text equal, and is not judged with more than 10 prompts not judged. Not a gate: if it fails or "
                "is not judged, arm 8's rate against Phase N's arm, described below, is void, and nothing else."))
    if fb:
        P.append(f"**Families.** G at {G_LEVEL}: arms 3 to 6 against arm 1, each eligible where the lower end of "
                 f"its interval is above {ELIGIBLE}. R: arms 3, 5 "
                 "and 6 against arm 4, each a one-sided t test of the mean log ratio against ln(1/0.98), "
                 f"Welch-Satterthwaite degrees of freedom; Holm at a family-wise {R_ALPHA} with m {R_M_FALLBACK} "
                 f"fixed, a comparison not judged taking p 1. D at {D_LEVEL_FALLBACK}: D1 arm 6 over arm 4 alone. "
                 "In G and D a comparison's verdict is faster when its interval lies above 1, slower when below 1, and "
                 "otherwise not shown.")
    else:
        P.append(f"**Families.** G at {G_LEVEL}: arms 3 to 7 against arm 1, each eligible where the lower end of "
                 f"its interval is above {ELIGIBLE}. R: arms 3, 5, "
                 "6 and 7 against arm 4, each a one-sided t test of the mean log ratio against ln(1/0.98), "
                 f"Welch-Satterthwaite degrees of freedom; Holm at a family-wise {R_ALPHA} with m {R_M} fixed, a "
                 f"comparison not judged taking p 1. D at {D_LEVEL}: D1 arm 6 over arm 4, D2 arm 7 over arm 5. In G "
                 "and D a comparison's verdict is faster when its interval lies above 1, slower when below 1, and "
                 "otherwise not shown.")
    if v.get("B"):
        P.append(predecessor_paragraph(v["B"]))
    if activity:
        P.append("**Activity on the host during the probe** (its `HOST_ACTIVITY.txt`). " + activity.strip())
    P.append("**Decision.** For requests at the file's default sampling, one at a time, thinking on, on prompts of "
             "Phase H's kind: among the alternatives Holm shows more than 2 % faster that are eligible in G, the one "
             "with the highest estimate in G, against arm 1; else depth "
             "2 with greedy drafts if eligible; else the eligible arm with the highest estimate in G; else no "
             "speculation, if every comparison of G is judged. Equal "
             f"estimates go to the first in R's order (arms 3, 5, 6{'' if fb else ', 7'}). With the verdicts withheld, "
             "with G2 not judged, or with no eligible arm and a comparison of G not judged, the setting is unchanged and "
             "no decision is made.")
    P.append("**No verdicts.** `analysis/q_report.py` computes none from a run that Phase N's paragraph \"No verdict "
             "is computed from a run\" would refuse, read with this phase's arms and its known-negative clause aside, "
             "or that fails Phase P's check of one request in flight; from one without a load pilot that passed at the "
             "run's commit, or at an ancestor that differs from it in this file alone, with no tracked file modified; "
             "without the clock offsets zeroed for the run and restored after it; without the kernel log read; without "
             "a record of every arm-run of the square; with a stop marker; without `ACTIVITY.txt`, below; or where one "
             "reason keeps half or more of the square's first answered attempts, a baseline's among them, from "
             "counting.")
    P.append("**Stopped runs and reruns.** The driver stops a run on a hang, a server with no warm-up, a failed "
             "zeroed check or a cause Phase D's \"Stopped runs\" names, its one-reason rule read per request, as \"No "
             "verdicts\" states it; a server that fails to load in a run is a crash, classed and retried like any "
             "other. A run that stops, or completes and gets no verdicts for a reason under \"No verdicts\" other than "
             "a missing `ACTIVITY.txt`, is committed with its cause and run once more from the start with the same "
             "seed, after a dated note of the cause; if that run gets no verdicts either, the phase reports none. The "
             "run judged is the first that completes with nothing under \"No verdicts\", whatever its verdicts are. "
             "But a completed run with no breach of the activity rule, whose KN1 failed, or whose KN2 failed or could "
             "not be judged, is not run again under this text unless its build, files, prompts, design or manifest "
             "settings were not the registered ones. A run with a breach of the activity rule, whatever else stopped it "
             "or withheld its verdicts, is run again only if no tool call or background task of the breach read a file "
             "of the run's directory other than the chain's log, one whose reads the logs cannot rule out counting as "
             "having read one; otherwise it is reported with its reason and not run again under this text. A run the "
             "operator or the agent stops, by a signal it sends or a command that ends it, meant to or not, is "
             "reported with its reason and not run again "
             "under this text; a stop from anything else, a lost terminal or a reboot that no signal or command of theirs caused "
             "among them, is run again as above. There is one rerun in all. A fault is a place where "
             "`analysis/q_report.py` does not do what this section says. It is fixed, every committed run of the phase "
             "is read again, which run is judged follows from that reading by the rules above, and the report as "
             "first printed is committed beside the new one, with a dated note. A fault is no reason to run again: once "
             "`analysis/q_report.py` has printed verdicts for a run, no further run is made, and if the fixed report "
             "finds no run to judge, the phase reports none.")
    P.append("**Activity during the run.** From `env.txt`'s date to `RUN_COMPLETE`, or, for a run that ends "
             "without it, to the driver's exit, no Claude Code session on the host, subagents included, makes a tool call but the starting session's reading of the chain's log (the "
             "log of the script that starts the driver), and none of their background tasks runs but the one that "
             "started the run. Before `analysis/q_report.py` first prints a run's report (the driver's `--retries` "
             "calls aside), and before any rerun, the session logs and the journal are read for this rule and for what "
             "stopped the run, and what they show is written to `ACTIVITY.txt` in "
             "the run's directory, a breach to `STOPPED.txt` too; no later reading of the logs or the journal changes "
             "which run is judged. SSH "
             "logins, system jobs and other activity found then are listed with the results.")
    P.append("**Scoring.** A range holds when the comparison's estimate, rounded half up to two decimals, lies within "
             "it, ends included; \"more than 1 % faster\" holds when the comparison is eligible; a D direction when "
             "D's verdict is it; R, where the setting is predicted to stay, when the decision is depth 2 with greedy "
             "drafts. A known negative is scored on its own status unless the run's build, files, "
             "prompts, design or manifest settings are not the registered ones; any other prediction is not scored when the verdicts are withheld or its comparison "
             "is not judged.")
    lines = ["**Predictions.** Each range is the probe's centre times exp(+/- (1.96 sqrt(se_probe^2 + se_run^2) + "
             f"s)): se_probe the standard error of the probe's mean log ratio over its prompts, se_run = sqrt(sigma^2 "
             f"/ {PROMPTS} + Phase N's block term) with sigma^2 the probe's variance between prompts, and s "
             f"{ses['s']:.4f} the difference between the logs of Phase N's and Phase P's depth-2 gains on identical "
             "text; a direction, or the setting, is predicted where its probability is at least 0.8 at both ends of "
             "every "
             "range it uses and at both variances; the setting also needs depth 2's eligibility predicted.", ""]
    for lab, c in g.items():
        lines.append(f"- {lab} ({c['pair']}): range {round2(c['lo'])} to {round2(c['hi'])}; "
                     + ("more than 1 % faster, predicted." if c["predicted_faster"] else "no direction predicted."))
    lines.append("- R: " + (f"the setting stays at depth 2 with greedy drafts (the bound on any rejection is "
                            f"{v['R_any_reject_bound']:.3f})." if v["setting_predicted"] else "the setting is not predicted."))
    for lab, c in d.items():
        lines.append(f"- {lab} ({c['pair']}): " + (f"{c['predicted']}, predicted." if c["predicted"]
                                                    else "no direction predicted."))
    lines.append("- KN1 and KN2 hold." if fb else "- KN1, KN2 and KN3 hold.")
    P.append("\n".join(lines))
    P.append("**Described, not judged.** The report also prints each G, R and D estimate (none where verdicts are "
             "withheld), the answered requests out of KN1, the collapses by Phase P's detector and G and the setting again "
             "without their prompts, arm 2's texts against arm 1's, crashes by class and requests not counted for their "
             "sampling"
             + ("." if fb else "; and, where KN3 holds, arm 8's decode rate over Phase N's depth-2 arm's: the "
                "exponential of the mean, over the prompts with 5 of 8 blocks counted, of arm 8's mean log rate less "
                "Phase N's, across two sessions and with no interval."))
    P.append("**Size and precision.** KN2's half-width on the log scale, with Phase N's block term for MTP against baseline and at the "
             "larger upper limit of the probe's between-prompt variance of the log ratio of seed 43 over seed 42, is "
             f"{v['KN2_half_width']:.4f}. Each G "
             "comparison's standard error, at the probe's variance and at its larger upper limit: "
             + "; ".join(f"{lab} {c['se_run']:.5f} and {c['se_run_ucl']:.5f}" for lab, c in g.items()) + ".")
    P.append("**Load pilot.** Each arm twice, two arm-runs on two servers, each on Phase N's pilot prompts, with N's "
             "checks and `LLAMA_TRACE=1`: the accepted-draft lines live on every MTP server and absent on every "
             "baseline, no restore line; every request's `-lv 4` sampling line its arm's sampling, and every server's "
             "`/props` the file's defaults; each prompt's text the same in an arm's two arm-runs; arm 2's text other than "
             "arm 1's on some prompt, and each `-prob` arm's other than its greedy partner's on some prompt. In each "
             f"arm-run, each MTP arm of arms 3 to {6 if fb else 7} accepts at least half the probe's "
             "share of drafted tokens for its type: "
             + ", ".join(f"{t} {f:.3f}" for t, f in v["floors"].items() if not (fb and t == "n3p"))
             + ("." if fb else f"; arm 8 at least Phase N's pilot floor at depth 2, {v['n8_floor']}.")
             + " Every load pilot is committed, and the run takes the newest. A pilot that fails on a fault of the "
             "harness, the build or the files is repaired and run again. Otherwise, a prompt whose texts in an arm's "
             "two arm-runs differ, each from a request KN1's rule would take (the pilot's `LLAMA_TRACE=1` aside), means this phase does not run as "
             "registered, and any other failure, a server crash or hang, the memory margin, an acceptance floor, a "
             "check of its sampling, or arm 2 or a `-prob` arm answering every pilot prompt as its partner, allows one "
             "more pilot after a dated note of its cause; a second such failure means the same.")
    P.append("**Not in this phase.** A temperature other than the file's and arm 8's 0; thinking off; depth 4; requests in flight; the old file.")
    return "\n\n".join(P) + "\n"


def main(argv: list[str]) -> int:
    if "--probe" not in argv:
        print("REFUSED: give --probe DIR, a directory bench/q_probe.py wrote", file=sys.stderr)
        return 2
    d = Path(argv[argv.index("--probe") + 1])
    try:
        summary, sha = read_probe(d, fixture_ok="--fixture" in argv)
        ses, tm = sessions(), times()
        v = figures(summary, ses, tm)
        if "B" in summary:
            rq, v["requests_sha"] = read_requests(d)
            v["B"] = predecessor_readings(summary["B"], rq)
            v["probe_prompts"] = probe_coverage(rq, run_prompts())
            v["probe_kn"] = probe_known_negatives(summary, rq)
        elif "fixture" not in summary:
            raise Refused("the probe's summary has no part B")
    except Refused as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return 2
    rel = str(d.resolve().relative_to(ROOT)) if d.resolve().is_relative_to(ROOT) else str(d)
    if "--section" in argv:
        note = d / "HOST_ACTIVITY.txt"
        sys.stdout.write(section(v, ses, sha, rel, note.read_text(encoding="utf-8") if note.is_file() else ""))
    else:
        extra = []
        if v.get("B"):
            extra = [f"probe requests sha256: {v['requests_sha']}", f"probe part C prompts: {v['probe_prompts']}",
                     *predecessor_lines(v["B"])]
            if v.get("probe_kn"):
                extra += probe_kn_lines(v["probe_kn"])
        sys.stdout.write("\n".join(labelled(v, ses, sha) + extra) + "\n")
        arms = [a for a, _ in ARMS] if v["time"]["choice"][0] != "6 arms" else \
            [a for a, _ in ARMS if a not in FALLBACK_DROP]
        for i, rw in enumerate(schedule(arms)):
            print(f"block {i}: {', '.join(rw)}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
