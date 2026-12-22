"""Phase Q's families on a run (~/qwen4-design/phase_q_memo.md, revision 5, section 6).

    python3 analysis/q_report.py RUN_DIR [--fallback]
    python3 analysis/q_report.py --retries N RUN_DIR
        the requests bench/run_d.sh sends again in retry round N (1 after the square, 2 after the
        first round): one line per arm-run, `ARM BLOCK TAG,TAG,...`, the arm-run's requests with
        no counted attempt so far, in the prompt file's order. An arm-run whose round-N directory
        exists has run that round and is not listed again.

RUN_DIR holds the runner's arm-runs, `sq1/<arm>__rep<b>.json` and the retry rounds'
`retry_<arm>_rep<b>/<arm>__rep0.json` and `retry2_...`, each with its rows. The report reads them
into a table (arm, block, tag) -> the first counted row in round order, a row counting under
Phase I's rules for a streamed request (analysis/i_report.py `row_problem`, read for the arm's
Phase N arm) on a server that completed its warm-up first, and computes:

- KN1, reproducibility: within each arm, a prompt's texts across the blocks where its request
  enters KN1 by the runner's record of the exclusion rule (`kn1_excluded` false: neither a retry
  round's, nor a second attempt, nor on a server after its arm-run's first; a row without the
  field does not enter). Pooled over the arms judged, at most 1 % of judged pairs may differ. A
  real failure withholds every verdict of G, R and D; an arm that cannot be judged (too few
  blocks, or more than 10 prompts not judged) withholds only that arm and the comparisons that
  use it.
- KN2, the A/A: arm 2 against arm 1 at 99 %, a closed interval that must contain 1. A failure,
  or KN2 not judged, withholds every verdict.
- KN3, the pipeline: arm 8's texts against Phase N's depth-2 texts, at least 99 % of judged
  prompts equal. Not a gate: a failure voids only arm 8's described items.
- G: arms 3 to 7 against arm 1 at 99 %; eligible when the lower bound is above 1.01.
- R: arms 3, 5, 6 and 7 against arm 4, each a one-sided t test of the mean log ratio against
  ln(1/0.98) with Welch-Satterthwaite degrees of freedom; Holm at a family-wise 0.025 with m
  fixed at 4 (3 under the fallback, arm 7 dropped); a comparison not judged takes p = 1 and stays
  in m.
- D: D1, arm 6 over arm 4, and D2, arm 7 over arm 5, at 97.5 % (D1 alone at 95 % under the
  fallback).
- The setting: unchanged and undecided when the verdicts are withheld or arm 4 is not judged;
  otherwise, among the alternatives Holm rejects that are eligible in G, the one with the highest
  G estimate; else depth 2 greedy, if eligible; else the eligible arm with the highest G estimate;
  else no speculation.

The estimator is Phase H's (analysis/a_report.py's `combined`): each prompt's log ratio averaged
over blocks, then over prompts, with a prompt and a block term. A prompt is left out of every
comparison if any counted request of arms 1 to 7 fails Phase A's 32-token or ending rule; a
prompt kept needs 5 of 8 blocks (4 of 6); a comparison is judged with at most 10 prompts left out.

Python 3 standard library only.
"""
from __future__ import annotations

import hashlib
import json
import math
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import a_report as A  # noqa: E402

ROUNDS = ("sq1", "retry", "retry2")
_QPLAN = None


def q_plan():
    """bench/q_plan.py, imported when first needed: what an arm's name means."""
    global _QPLAN
    if _QPLAN is None:
        import importlib.util
        spec = importlib.util.spec_from_file_location("q_plan_for_report", ROOT / "bench" / "q_plan.py")
        _QPLAN = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_QPLAN)  # type: ignore[union-attr]
    return _QPLAN

ARMS = ("baseline-u4897f07-mtp1207-t1", "baseline-u4897f07-mtp1207-t1-s43", "spec-mtpe-n1-u4897f07-mtp1207-t1",
        "spec-mtpe-n2-u4897f07-mtp1207-t1", "spec-mtpe-n3-u4897f07-mtp1207-t1",
        "spec-mtpe-n2-u4897f07-mtp1207-t1-prob", "spec-mtpe-n3-u4897f07-mtp1207-t1-prob",
        "spec-mtpe-n2-u4897f07-mtp1207")
ARM = {i + 1: a for i, a in enumerate(ARMS)}
T1_ARMS = tuple(ARM[i] for i in range(1, 8))
FALLBACK_DROP = (ARM[7], ARM[8])
ALPHA = 0.05
G_LEVEL = 1 - ALPHA / 5
D_LEVEL = 1 - ALPHA / 2
D_LEVEL_FALLBACK = 1 - ALPHA
KN2_LEVEL = 0.99
R_ALPHA = 0.025
R_M, R_M_FALLBACK = 4, 3
MARGIN = 1 / 0.98
ELIGIBLE = 1.01
KN_SHARE = 0.01
MAX_OUT = 10
SHORT = 32
G_ARMS = (3, 4, 5, 6, 7)
R_ALTS = {"R1": 3, "R2": 5, "R3": 6, "R4": 7}


def text_of(r: dict) -> str:
    return hashlib.sha256(((r.get("reasoning_content") or "") + "\x00" + (r.get("content") or "")).encode()).hexdigest()


def ok(r: dict) -> bool:
    return ((r.get("predicted_n") or 0) >= SHORT and r.get("finish_reason") in ("length", "stop")
            and (r.get("predicted_ms") or 0) > 0)


def record_path(run_dir: Path, rnd: str, arm: str, block: int) -> Path:
    if rnd == "sq1":
        return run_dir / "sq1" / f"{arm}__rep{block}.json"
    return run_dir / f"{rnd}_{arm}_rep{block}" / f"{arm}__rep0.json"


def prompt_meta() -> tuple[list[str], dict]:
    import h_report as H  # noqa: E402
    return H.prompt_meta()


def row_why(row: dict, arm: str, servers: dict, meta: dict) -> str | None:
    """Why an answered request does not count, or None: its server completed a warm-up request before it, and
    Phase I's rules for a streamed request, read for the arm's Phase N arm."""
    import i_report as IR  # noqa: E402
    k = row.get("server_instance")
    if k not in servers:
        return f"no record of its server instance {k}"
    w = servers[k].get("warmup")
    if not (isinstance(w, dict) and w.get("ok") is True):
        return f"its server completed no warm-up request before it ({w!r})"
    return IR.row_problem(row, q_plan().arm_spec(arm)["n_arm"], meta)


def square(run_dir: Path) -> list[list[str]]:
    man = run_dir / "sq1" / "manifest.json"
    try:
        sched = json.loads(man.read_text(encoding="utf-8")).get("schedule")
    except (OSError, ValueError) as e:
        raise SystemExit(f"{man} cannot be read: {e}")
    if not (isinstance(sched, list) and sched and all(isinstance(r, list) for r in sched)):
        raise SystemExit(f"{man} holds no schedule")
    return sched


def attempts(run_dir: Path, rounds=ROUNDS, meta: dict | None = None) -> list[dict]:
    """Every answered attempt of every arm-run in the square's schedule, in round order, each counted or not."""
    meta = prompt_meta()[1] if meta is None else meta
    out = []
    for rnd in rounds:
        for b, row in enumerate(square(run_dir)):
            for arm in row:
                f = record_path(run_dir, rnd, arm, b)
                try:
                    res = json.loads(f.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    continue
                servers = {s.get("instance"): s for s in res.get("servers") or []}
                for r in res.get("rows") or []:
                    why = row_why(r, arm, servers, meta)
                    out.append({"round": rnd, "arm": arm, "block": b, "tag": r.get("tag"), "row": r,
                                "attempt": r.get("attempt"), "ok": why is None, "why": why or ""})
    return out


def load(run_dir: Path, arms=ARMS, meta: dict | None = None) -> tuple[dict, int]:
    """(arm, block, tag) -> the first counted row in round order, and the number of blocks."""
    tab: dict = {}
    for a in attempts(run_dir, meta=meta):
        if a["ok"] and a["arm"] in arms:
            tab.setdefault((a["arm"], a["block"], a["tag"]), a["row"])
    return tab, len(square(run_dir))


def common_reason(att: list[dict]):
    """(reason, count, of) when, of the square's requests whose first attempt was answered, half or more do not
    count on it for one reason, a baseline's among them (analysis/g_report.py's rule); else None."""
    import re
    first = [a for a in att if a["round"] == "sq1" and a["attempt"] == 1]
    why: dict = {}
    for a in first:
        if not a["ok"]:
            why.setdefault(re.sub(r"\d+|'[^']*'|\{[^}]*\}|\[[^\]]*\]", "#", a["why"]), []).append(a["arm"])
    for k, arms in sorted(why.items(), key=lambda kv: -len(kv[1])):
        if len(arms) * 2 >= len(first) and any(a.startswith("baseline-") for a in arms):
            return k, len(arms), len(first)
    return None


def retries(run_dir: Path, n: int) -> list[tuple[str, int, list[str]]]:
    """(arm, block, tags) for retry round n: each arm-run's requests with no counted attempt in the rounds
    before it, in the prompt file's order."""
    order, meta = prompt_meta()
    att = attempts(run_dir, ROUNDS[:n], meta)
    common = common_reason(att)
    if common:
        raise SystemExit(f"{common[1]} of the square's {common[2]} requests whose first attempt was answered, a "
                         f"baseline's among them, do not count on it for one reason, '{common[0]}': it is the run's, "
                         f"and retries would repeat it")
    done = {(a["arm"], a["block"], a["tag"]) for a in att if a["ok"]}
    out = []
    for b, row in enumerate(square(run_dir)):
        for arm in row:
            if (run_dir / f"{ROUNDS[n]}_{arm}_rep{b}").exists():
                continue
            tags = [t for t in order if (arm, b, t) not in done]
            if tags:
                out.append((arm, b, tags))
    return out


def min_blocks(blocks: int) -> int:
    return 5 if blocks >= 8 else 4


def left_out(tab: dict, arms=T1_ARMS) -> set:
    return {t for (a, _, t), r in tab.items() if a in arms and not ok(r)}


def estimate(tab: dict, a: str, b: str, gone: set, level: float, blocks: int, units: list[str]) -> dict:
    """Phase H's estimator, a over b."""
    per: dict = {}
    for (arm, blk, t), ra in tab.items():
        if arm != a or t in gone:
            continue
        rb = tab.get((b, blk, t))
        if rb is None:
            continue
        per.setdefault(t, {})[blk] = math.log(ra["predicted_n"] / ra["predicted_ms"]) - math.log(
            rb["predicted_n"] / rb["predicted_ms"])
    need = min_blocks(blocks)
    kept = [t for t in units if t not in gone and len(per.get(t, {})) >= need]
    out = {"judged": len(kept) >= len(units) - MAX_OUT, "kept": len(kept), "level": level,
           "m": None, "se": None, "df": None, "lo": None, "hi": None}
    blks = sorted({x for t in kept for x in per[t]})
    if len(kept) < 2 or len(blks) < 2:
        out["judged"] = False
        return out
    pp = [st.mean(per[t].values()) for t in kept]
    pb = [st.mean([per[t][x] for t in kept if x in per[t]]) for x in blks]
    m, se, df = A.combined(pp, pb)
    lo, hi = A.interval(m, se, df, level)
    out.update(m=m, se=se, df=df, lo=lo, hi=hi)
    return out


def ratio(e: dict, k: str = "m") -> float | None:
    return None if e.get(k) is None else math.exp(e[k])


def verdict(e: dict, thr: float = 1.0) -> str:
    if not e["judged"]:
        return "not judged"
    if math.exp(e["lo"]) > thr:
        return "faster"
    if math.exp(e["hi"]) < 1.0:
        return "slower"
    return "not shown"


def contains_one(lo: float, hi: float) -> bool:
    """KN2's interval is closed: its ends count."""
    return lo <= 1.0 <= hi


def eligible(e: dict) -> bool:
    return bool(e.get("judged") and math.exp(e["lo"]) > ELIGIBLE)


def kn1(tab: dict, blocks: int, units: list[str]) -> dict:
    """Reproducibility, judged per arm and pooled: (arm, prompt) pairs over the blocks where the
    request enters KN1 by the runner's record of the exclusion rule (`kn1_excluded` false)."""
    need = min_blocks(blocks)
    arms = sorted({a for a, _, _ in tab}, key=lambda a: ARMS.index(a) if a in ARMS else 99)
    per_arm = {}
    pairs = differ = 0
    for a in arms:
        judged = diff = nj = 0
        for t in units:
            texts = [text_of(r) for (x, _, tt), r in tab.items() if x == a and tt == t
                     and r.get("kn1_excluded") is False]
            if len(texts) < need:
                nj += 1
                continue
            judged += 1
            diff += len(set(texts)) > 1
        arm_judged = nj <= MAX_OUT
        per_arm[a] = {"judged_pairs": judged, "differ": diff, "not_judged_prompts": nj, "judged": arm_judged}
        if arm_judged:
            pairs += judged
            differ += diff
    share = differ / pairs if pairs else None
    return {"per_arm": per_arm, "pairs": pairs, "differ": differ, "share": share,
            "failed": share is not None and share > KN_SHARE, "not_judged_arms": [a for a, v in per_arm.items() if not v["judged"]]}


def kn3(tab: dict, n_texts: dict | None) -> dict:
    arm = ARM[8]
    if n_texts is None:
        return {"status": "not judged", "why": "no Phase N texts"}
    eq = ne = 0
    for (a, _, t), r in tab.items():
        if a != arm or n_texts.get(t) is None:
            continue
        if text_of(r) == n_texts[t]:
            eq += 1
        else:
            ne += 1
    tot = eq + ne
    if tot == 0:
        return {"status": "not judged", "equal": 0, "judged": 0}
    return {"status": "holds" if eq / tot >= 1 - KN_SHARE else "fails", "equal": eq, "judged": tot}


def holm(ps: dict, alpha: float, m: int) -> dict:
    """Holm's step-down at family-wise alpha with m fixed: the j-th smallest p (1-based) is rejected
    while every one before it was and p <= alpha / (m - j + 1)."""
    order = sorted(ps, key=lambda k: (ps[k], k))
    out = {k: False for k in ps}
    for j, k in enumerate(order, 1):
        if ps[k] <= alpha / (m - j + 1):
            out[k] = True
        else:
            break
    return out


def p_margin(e: dict) -> float:
    """One-sided p of `mean log ratio > ln(1/0.98)`, t with Welch-Satterthwaite df; p = 1 when the
    comparison is not judged."""
    if not e or not e.get("judged") or e.get("se") in (None, 0):
        return 1.0
    t = (e["m"] - math.log(MARGIN)) / e["se"]
    return 1.0 - A.t_cdf(t, e["df"])


def families(tab: dict, blocks: int, *, fallback: bool = False, failing: set | None = None,
             n_texts: dict | None = None, units: list[str] | None = None) -> dict:
    failing = set(failing or ())
    units = units if units is not None else sorted({t for _, _, t in tab})
    gone = left_out(tab)
    k1 = kn1(tab, blocks, units)
    out_arms = set(k1["not_judged_arms"]) | failing
    if fallback:
        out_arms |= set(FALLBACK_DROP)

    def usable(*nums):
        return all(ARM[n] not in out_arms for n in nums)

    def est(a, b, level):
        if not usable(a, b):
            return {"judged": False, "why": "an arm is not judged"}
        return estimate(tab, ARM[a], ARM[b], gone, level, blocks, units)

    kn2 = est(2, 1, KN2_LEVEL)
    if kn2["judged"]:
        kn2["holds"] = contains_one(math.exp(kn2["lo"]), math.exp(kn2["hi"]))
    else:
        kn2["holds"] = None
    withheld = k1["failed"] or kn2["holds"] is not True
    fam: dict = {"KN1": k1, "KN2": kn2, "KN3": kn3(tab, n_texts), "withheld": withheld, "left_out": sorted(gone),
                 "G": {}, "R": {}, "D": {}}
    if withheld:
        fam["setting"] = {"decision": "none", "why": "verdicts withheld: " + (
            "KN1 failed" if k1["failed"] else "KN2 failed" if kn2["holds"] is False else "KN2 not judged")}
        return fam
    for n in G_ARMS:
        if fallback and ARM[n] in FALLBACK_DROP:
            continue
        e = est(n, 1, G_LEVEL)
        e["verdict"] = verdict(e)
        e["eligible"] = eligible(e)
        fam["G"][ARM[n]] = e
    m = R_M_FALLBACK if fallback else R_M
    alts = {k: v for k, v in R_ALTS.items() if not (fallback and ARM[v] in FALLBACK_DROP)}
    ps = {}
    for lab, n in alts.items():
        e = est(n, 4, 0.95)
        ps[lab] = p_margin(e)
        fam["R"][lab] = {"arm": ARM[n], "p": ps[lab], "judged": e.get("judged", False), "m": e.get("m")}
    rej = holm(ps, R_ALPHA, m)
    for lab in ps:
        fam["R"][lab]["shown_more_than_2_pct_faster"] = rej[lab]
    fam["R_m"] = m
    dl = D_LEVEL_FALLBACK if fallback else D_LEVEL
    for lab, (a, b) in (("D1", (6, 4)), ("D2", (7, 5))):
        if fallback and lab == "D2":
            continue
        e = est(a, b, dl)
        e["verdict"] = verdict(e)
        fam["D"][lab] = e
    fam["setting"] = setting(fam, usable(4))
    return fam


def setting(fam: dict, arm4_judged: bool) -> dict:
    g = fam["G"]
    if not arm4_judged or not g.get(ARM[4], {}).get("judged"):
        return {"decision": "none", "why": "arm 4 (depth 2 greedy) is not judged: the setting is unchanged, undecided"}
    passed = [fam["R"][lab]["arm"] for lab in fam["R"] if fam["R"][lab]["shown_more_than_2_pct_faster"]
              and g.get(fam["R"][lab]["arm"], {}).get("eligible")]
    if passed:
        best = max(passed, key=lambda a: g[a]["m"])
        return {"decision": best, "why": "shown more than 2 % faster than depth 2 greedy under Holm, eligible"}
    if g[ARM[4]]["eligible"]:
        return {"decision": ARM[4], "why": "depth 2 greedy stays"}
    el = [a for a, e in g.items() if e.get("eligible")]
    if el:
        best = max(el, key=lambda a: g[a]["m"])
        return {"decision": best, "why": "depth 2 greedy is not eligible: the eligible arm with the highest estimate"}
    return {"decision": "no speculation", "why": "no MTP arm is eligible"}


def report(fam: dict) -> str:
    L = ["# Phase Q report", ""]
    k1 = fam["KN1"]
    L.append(f"KN1: {k1['differ']} of {k1['pairs']} judged pairs differ; " + ("FAILED" if k1["failed"] else "holds")
             + (f"; not judged: {', '.join(k1['not_judged_arms'])}" if k1["not_judged_arms"] else ""))
    kn2 = fam["KN2"]
    L.append("KN2: " + ("not judged" if not kn2.get("judged") else
                        f"{ratio(kn2):.4f} ({ratio(kn2, 'lo'):.4f} to {ratio(kn2, 'hi'):.4f}), "
                        + ("holds" if kn2["holds"] else "FAILS")))
    L.append(f"KN3: {fam['KN3']['status']}")
    if fam["withheld"]:
        L.append(f"Verdicts withheld. {fam['setting']['why']}")
        return "\n".join(L) + "\n"
    for a, e in fam["G"].items():
        L.append(f"G {a}: " + (e["verdict"] if not e["judged"] else
                                f"{ratio(e):.4f} ({ratio(e, 'lo'):.4f} to {ratio(e, 'hi'):.4f}), {e['verdict']}"
                                + (", eligible" if e["eligible"] else "")))
    for lab, r in fam["R"].items():
        L.append(f"{lab} {r['arm']}: p {r['p']:.4g}, " + ("shown more than 2 % faster" if
                                                           r["shown_more_than_2_pct_faster"] else "not shown"))
    for lab, e in fam["D"].items():
        L.append(f"{lab}: {e['verdict']}")
    L.append(f"Setting: {fam['setting']['decision']} ({fam['setting']['why']})")
    return "\n".join(L) + "\n"


def main(argv: list[str]) -> int:
    if argv[:1] == ["--retries"]:
        if len(argv) != 3 or argv[1] not in ("1", "2"):
            print("usage: q_report.py --retries 1|2 RUN_DIR", file=sys.stderr)
            return 2
        for arm, b, tags in retries(Path(argv[2]), int(argv[1])):
            print(f"{arm} {b} {','.join(tags)}")
        return 0
    if not argv:
        print(__doc__)
        return 2
    run = Path(argv[0])
    tab, blocks = load(run)
    sys.stdout.write(report(families(tab, blocks, fallback="--fallback" in argv)))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
