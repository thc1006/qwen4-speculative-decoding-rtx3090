"""Phase F, from Phase E's logs: how often the target's graph was rebuilt.

    python3 analysis/f_reuse.py results/e1_<stamp>

Read-only. Over the arm-runs `analysis/d_report.py` counts,
for every arm: the server prints, after each request, `graphs reused = N`,
the TARGET context's count of decodes whose llama graph was reused
(`tools/server/server-context.cpp:806-808`, `llama_perf_context(ctx_tgt)`;
the count is not reset while the server runs, `src/llama-context.cpp:4175`).
Differenced per request and summed over the requests' steps (n - 1 -
accepted, as `analysis/e_more.py` counts them):

    rebuilt share = 1 - (reuse delta) / steps

The prompt's own decodes are in neither the steps nor, being of other sizes,
the reuses. A rebuilt graph gets a new `uid` (`ggml/src/ggml-backend.cpp:2087`),
so the CUDA backend compares its node properties with those of the last graph
under the same key; a reused one skips that (`ggml-cuda.cu:3143-3150`).

Also, with `analysis/e_more.py`'s own function for the drafting timer: the
step, the drafting per step and the rest; tokens per step, (n - 1) over steps;
the mean verification width, 1 + drafted per step; draft calls and drafts
generated per step, from which the draft head's passes per step follow (at
depth 2 a call that drafted nothing ran the head once, any other twice).
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

REUSED = re.compile(r"print_timing: id\s+\d+ \| task\s+-?\d+ \|\s+graphs reused =\s+(\d+)")


def collect(repo: Path, run_dir: Path):
    sys.path.insert(0, str(repo / "analysis"))
    import d_report as D  # noqa: E402
    import e_more as E  # noqa: E402

    data, _ = D.load(run_dir if run_dir.is_absolute() else repo / run_dir)
    cells = data["cells"]
    base = [r for (rep, arm), res in cells.items() if D.is_baseline(arm) for r in res["rows"]]
    plain = sum(r["predicted_ms"] for r in base) / sum(r["predicted_n"] - 1 for r in base)
    out = {}
    for arm in data["arms"]:
        n = steps = gen = reused = drafted = calls = drafts = bad = 0
        ms = dur = 0.0
        for (rep, a), res in sorted(cells.items()):
            if a != arm:
                continue
            text = D.read_text(Path(res.get("_dir", ".")) / str(res.get("server_log") or ""))
            rows = res.get("rows") or []
            vals = [int(v) for v in REUSED.findall(text or "")]
            q = E.per_request(res) if D.is_mtp(arm) else [(0, 0, 0.0)] * len(rows)
            if text is None or len(vals) != len(rows) + 1 or q is None:
                bad += 1
                continue
            for (c, g, dg), r, v0, v1 in zip(q, rows, vals, vals[1:]):
                steps += r["predicted_n"] - 1 - (r.get("draft_n_accepted") or 0)
                gen += r["predicted_n"] - 1
                reused += v1 - v0
                ms += r["predicted_ms"]
                dur += dg
                drafted += r.get("draft_n") or 0
                calls, drafts, n = calls + c, drafts + g, n + 1
        if steps:
            out[arm] = dict(n=n, steps=steps, tps=gen / steps, reused=reused / steps,
                            step=ms / steps, dps=dur / steps, rest=(ms - dur) / steps,
                            w=1 + drafted / steps, calls=calls / steps, drafts=drafts / steps,
                            bad=bad, mtp=D.is_mtp(arm), truncated=D.is_truncated(arm),
                            depth=D.depth(arm) if D.is_mtp(arm) else 0)
    a, b = out["spec-mtpe-n1"], out["spec-mtpe-n2"]
    slope = (b["rest"] - a["rest"]) / (b["w"] - a["w"])
    icpt = a["rest"] - slope * a["w"]
    for o in out.values():
        o["excess"] = o["rest"] - (icpt + slope * o["w"]) if o["mtp"] else None
    return out, plain, (icpt, slope)


def main(argv: list[str]) -> int:
    repo, run_dir = Path(__file__).resolve().parents[1], Path(argv[0])
    out, plain, (icpt, slope) = collect(repo, run_dir)
    print(f"# Phase F: target graph rebuilds per step in {run_dir.name} (read-only, from the logs)\n")
    print(f"A plain token: {plain:.3f} ms.\n")
    print("| arm | requests | steps | tokens per step | target graph reused, per step | rebuilt share | "
          "drafting, ms | rest, ms | width | rest less the n1-n2 line, ms |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for arm, o in out.items():
        ex = "" if o["excess"] is None else f"{o['excess']:.3f}"
        print(f"| {arm} | {o['n']} | {o['steps']} | {o['tps']:.3f} | {o['reused']:.3f} | {1 - o['reused']:.3f} | "
              f"{o['dps']:.3f} | {o['rest']:.3f} | {o['w']:.3f} | {ex} |"
              + (f" ({o['bad']} arm-runs left out)" if o["bad"] else ""))
    print(f"\nThe line through spec-mtpe-n1's and spec-mtpe-n2's rest: {icpt:.3f} + {slope:.3f} x width, ms. "
          f"Widths above 3 (depths 4 and 8) are outside the two points it rests on.\n")
    print("| arm | width | rest less the line, ms | rebuilt share | ms per rebuilt step |")
    print("|---|---|---|---|---|")
    for arm, o in out.items():
        if o["truncated"]:
            share = 1 - o["reused"]
            print(f"| {arm} | {o['w']:.3f} | {o['excess']:.3f} | {share:.3f} | {o['excess'] / share:.3f} |")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
