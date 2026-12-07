"""Phase F: how precisely Phase E's data give the truncated arm's excess, per prompt and block.

    python3 analysis/f_precision.py results/e1_<stamp>

Read-only. For each block and prompt in which spec-mtpe-n1, spec-mtpe-n2 and
the truncated arm (TRUNC, spec-mtpe-n2-p30) all counted: each request's rest of the step, (predicted_ms
less its drafting time from the log) over its steps, and its width, 1 +
drafted over steps; the excess is its rest less the line
through the two untruncated requests' (width, rest) at its width. Combined
over prompts and blocks as Phase A's estimator combines log ratios
(a_report.combined: a prompt and a block term, Welch-Satterthwaite df). Also
the same for spec-mtpe-n2's rest less spec-mtpe-n1's, as a stand-in for the
spread of a two-arm difference of rests (the -r0 contrast's form).
"""
import statistics as st
import sys
from pathlib import Path

TRUNC = "spec-mtpe-n2-p30"


def main(argv):
    repo, run_dir = Path(__file__).resolve().parents[1], Path(argv[0])
    sys.path.insert(0, str(repo / "analysis"))
    import a_report as A
    import d_report as D
    import e_more as E
    data, _ = D.load(repo / run_dir)
    cells = data["cells"]

    def per_req(rep, arm):
        res = cells.get((rep, arm))
        if res is None:
            return None
        q = E.per_request(res)
        if q is None:
            return None
        out = {}
        for (c, g, dg), r in zip(q, res["rows"]):
            s = r["predicted_n"] - 1 - (r.get("draft_n_accepted") or 0)
            if s <= 0:
                continue
            out[r["tag"]] = ((r["predicted_ms"] - dg) / s, 1 + (r.get("draft_n") or 0) / s)
        return out

    ex, dd = {}, {}
    for rep in D.blocks_of(cells):
        a, b, p = per_req(rep, "spec-mtpe-n1"), per_req(rep, "spec-mtpe-n2"), per_req(rep, TRUNC)
        if not (a and b and p):
            continue
        for t in set(a) & set(b) & set(p):
            (r1, w1), (r2, w2), (rp, wp) = a[t], b[t], p[t]
            if w2 - w1 < 0.5:
                continue
            ex[(rep, t)] = rp - (r1 + (r2 - r1) * (wp - w1) / (w2 - w1))
            dd[(rep, t)] = r2 - r1
    for name, v in ((f"excess of {TRUNC} over the n1-n2 line, ms a step", ex),
                    ("spec-mtpe-n2's rest less spec-mtpe-n1's, ms a step", dd)):
        reps = sorted({k[0] for k in v}); tags = sorted({k[1] for k in v})
        pp = [st.mean(v[(r, t)] for r in reps if (r, t) in v) for t in tags]
        pb = [st.mean(v[(r, t)] for t in tags if (r, t) in v) for r in reps]
        m, se, df = A.combined(pp, pb)
        lo, hi = A.interval(m, se, df, 0.975)
        print(f"{name}: {m:.3f} (97.5 %: {lo:.3f} to {hi:.3f}), half-width {(hi - lo) / 2:.3f}, "
              f"{len(reps)} blocks, {len(tags)} prompts, {len(v)} cells")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
