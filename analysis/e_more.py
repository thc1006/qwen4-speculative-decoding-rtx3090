"""Phase E, described after the run: where a truncated arm's step time goes.

    python3 analysis/e_more.py results/e1_<stamp>

Written after the e1 run and its report; nothing here is registered. Over the
arm-runs `analysis/d_report.py` counts, for each MTP arm, from the responses
and the server log:

- a step's time: the requests' predicted_ms over their steps (n - 1 -
  accepted), in ms and in plain-token times, a plain token being the
  baselines' predicted_ms over predicted_n - 1;
- drafting per step: the server's own timer around the draft call (`dur g`
  in the log's cumulative statistics line, differenced per request) over the
  steps; host time that waits for the draft's tokens;
- the rest of the step, the first less the second: the target's verification,
  the draft head's re-run over the verified tokens after every target pass
  (`common_speculative_process`, which the server's statistics do not time),
  and everything else the server does per step;
- the mean verification width, 1 + drafted tokens per step, and the share of
  draft calls that returned no draft.

The rest is a residual, not a measured component.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import d_report as D  # noqa: E402

DUR = re.compile(r"statistics\s+draft-mtp: #calls\(b,g,a\) =\s*\d+\s+(\d+)\s+\d+, #gen drafts =\s*(\d+), .*?"
                 r"dur\(b,g,a\) = ([0-9.]+), ([0-9.]+), ([0-9.]+) ms")


def per_request(res: dict):
    """Per measured request: (draft calls, drafts generated, drafting ms), or None."""
    text = D.read_text(Path(res.get("_dir", ".")) / str(res.get("server_log") or ""))
    if text is None:
        return None
    lines = [(int(c), int(g), float(dg)) for c, g, _, dg, _ in DUR.findall(text)]
    if len(lines) != len(res.get("rows") or []) + 1:
        return None
    return [(b[0] - a[0], b[1] - a[1], b[2] - a[2]) for a, b in zip(lines, lines[1:])]


def main(argv: list[str]) -> int:
    run_dir = Path(argv[0])
    data, problems = D.load(run_dir)
    cells = data["cells"]
    base = [r for (rep, arm), res in cells.items() if D.is_baseline(arm) for r in res["rows"]]
    plain = sum(r["predicted_ms"] for r in base) / sum(r["predicted_n"] - 1 for r in base)
    print(f"# Phase E, where a step's time goes (described, after the run): {run_dir.name}\n")
    print(f"A plain token: {plain:.3f} ms, the baselines' predicted_ms over predicted_n - 1, "
          f"{len(base)} requests.\n")
    print("| arm | requests | steps | step, ms | step, plain tokens | drafting per step, ms | "
          "rest of the step, ms | rest, plain tokens | verification width | draft calls with no draft |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for arm in data["arms"]:
        if not D.is_mtp(arm):
            continue
        ms = steps = drafted = calls = drafts = n = 0
        dur = 0.0
        for (rep, a), res in sorted(cells.items()):
            if a != arm:
                continue
            q = per_request(res)
            if q is None:
                print(f"- rep{rep} {arm}: its log's statistics lines do not pair with its requests; left out")
                continue
            for (c, g, dg), r in zip(q, res["rows"]):
                ms += r["predicted_ms"]
                steps += r["predicted_n"] - 1 - (r.get("draft_n_accepted") or 0)
                drafted += r.get("draft_n") or 0
                calls, drafts, dur, n = calls + c, drafts + g, dur + dg, n + 1
        if not steps:
            continue
        step, dps = ms / steps, dur / steps
        print(f"| {arm} | {n} | {steps} | {step:.3f} | {step / plain:.3f} | {dps:.3f} | {step - dps:.3f} | "
              f"{(step - dps) / plain:.3f} | {1 + drafted / steps:.3f} | {(calls - drafts) / calls:.3f} |")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
