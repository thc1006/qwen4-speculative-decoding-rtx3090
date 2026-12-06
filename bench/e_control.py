"""Phase E's positive control, read from its load pilot's records.

    python3 bench/e_control.py results/pilot/eload_<stamp>
        reads the pilot, writes e_control.json beside it, exits 0 when it passes
    python3 bench/e_control.py --require results/pilot/eload_<stamp> --commit <sha>
        what bench/run_d.sh runs before D_RUN=e1: the control read again from the
        records, the same as e_control.json, passing, from a pilot that ran on
        <sha> with no tracked file modified

PREREGISTRATION.md, Phase E, "Load pilot and positive control", over each
arm's two requests:

- every truncated arm shows more draft calls than drafts generated (a step
  whose draft was cut at its first position drafts nothing);
- its drafts average fewer tokens than the depth less 0.1, less 0.5 at depth 8;
- every truncated arm drafted at least 0.05 tokens per step, a step being
  n - 1 - accepted per request, accepted the server's count;
- both untruncated arms show draft calls equal to drafts generated, and drafts
  averaging at least the depth less 0.05.

The draft calls, drafts generated, drafted and accepted tokens are the
server's, per request (the runner's `log_request_counts`); n, the tokens the
request generated, is the response's. Before that, every one of the eight arm-runs must be the
registered one: started and not crashed, the argv analysis/d_report.py requires (one
--spec-draft-p-min, the arm's value), speculation started, and the log's
n_max, n_min, p_min and backend_sampling the registered ones. Anything missing
or different fails the control. The comparisons are made in integers.
"""
from __future__ import annotations

import json
import re
import sys
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import d_report as D  # noqa: E402

PROMPTS = 2           # the load pilot's requests per arm (retest_runner.LOAD_PILOT_PROMPTS)
CUT = {2: Fraction(1, 10), 4: Fraction(1, 10), 8: Fraction(1, 2)}   # a truncated arm's drafts average below
                                                                    # the depth less this
MARGIN = Fraction(5, 100)       # an untruncated arm's drafts average at least the depth less this
PER_STEP = Fraction(5, 100)     # a truncated arm drafts at least this many tokens a step
COUNTS = ("predicted_n", "log_draft_calls", "log_gen_drafts", "log_drafted", "log_accepted")
VERDICT = "e_control.json"
ARMS = [a for a in D.RUNS["e1"]["arms"] if D.is_mtp(a)]


def read_json(p: Path):
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def checks(arm: str, c: dict) -> list[str]:
    """Every registered check one arm's counts fail."""
    out, n = [], D.depth(arm)
    mean = Fraction(c["drafted"], c["drafts"]) if c["drafts"] else None
    if D.is_truncated(arm):
        if not c["calls"] > c["drafts"]:
            out.append(f"{arm}: {c['calls']} draft calls, not more than its {c['drafts']} drafts")
        if not (mean is not None and mean < n - CUT[n]):
            out.append(f"{arm}: drafts average {_f(mean)} tokens, not fewer than {_f(n - CUT[n])}")
        if not (c["steps"] > 0 and Fraction(c["drafted"], c["steps"]) >= PER_STEP):
            out.append(f"{arm}: {c['drafted']} tokens drafted over {c['steps']} steps, fewer than "
                       f"{_f(PER_STEP)} a step")
    else:
        if c["calls"] != c["drafts"]:
            out.append(f"{arm}: {c['calls']} draft calls, not equal to its {c['drafts']} drafts")
        if not (mean is not None and mean >= n - MARGIN):
            out.append(f"{arm}: drafts average {_f(mean)} tokens, fewer than {_f(n - MARGIN)}")
    return out


def _f(x) -> str:
    return "-" if x is None else f"{float(x):.4f}"


def control(pilot: Path) -> dict:
    """The control's verdict and the counts it read, as e_control.json holds them."""
    why: list[str] = []
    env = D.read_text(pilot / "env.txt") or ""
    git = re.search(r"^git: ([0-9a-f]{40}) (\d+) modified tracked files$", env, re.M)
    if not re.search(r"^pilot: load-e1 ", env, re.M):
        why.append("env.txt does not record a Phase E load pilot (pilot: load-e1)")
    if not git:
        why.append("env.txt records no commit")
    if not (pilot / "RUN_COMPLETE").exists():
        why.append("the driver did not write RUN_COMPLETE")
    sub = pilot / "e1"
    if not (sub / "RUN_COMPLETE.json").exists():
        why.append("the runner did not write e1/RUN_COMPLETE.json")
    man = read_json(sub / "manifest.json")
    if not isinstance(man, dict):
        why.append("e1/manifest.json is missing or not JSON")
        man = {}
    elif not (man.get("load_pilot") is True and man.get("think") == "on"
              and sorted(man.get("arms") or {}) == sorted(ARMS)):
        why.append(f"e1/manifest.json is not the pilot of the eight MTP arms with thinking on "
                   f"(load_pilot {man.get('load_pilot')!r}, think {man.get('think')!r}, "
                   f"arms {sorted(man.get('arms') or {})})")
    counts = {}
    for arm in ARMS:
        r = read_json(sub / f"{arm}__rep0.json")
        if not isinstance(r, dict):
            why.append(f"{arm}: no record")
            continue
        if r.get("crashed"):
            why.append(f"{arm}: crashed ({(r['crashed'] or {}).get('error')})")
            continue
        if man and r.get("argv") != D.argv_of(man, arm):
            why.append(f"{arm}: its argv is not the registered one")
        if (r.get("argv") or []).count(D.PMIN_FLAG) != 1:
            why.append(f"{arm}: its argv carries {D.PMIN_FLAG} {(r.get('argv') or []).count(D.PMIN_FLAG)} times")
        facts = r.get("server_log_facts") or {}
        if not (facts.get("spec_started") and facts.get("spec_stats_types") == ["draft-mtp"]):
            why.append(f"{arm}: its log does not show draft-mtp starting")
        got = facts.get("spec_params") or {}
        want = {**D.PARAMS[arm], "backend_sampling": 1}
        bad = {k: got.get(k) for k in want if D._num(got.get(k)) != want[k]}
        if bad:
            why.append(f"{arm}: its log shows {bad}, not the registered {want}")
        rows = r.get("rows") or []
        if len(rows) != PROMPTS or not all(
                isinstance(x.get(k), int) and not isinstance(x.get(k), bool) and x[k] >= 0
                for x in rows for k in COUNTS):
            why.append(f"{arm}: not {PROMPTS} requests with their server counts (draft calls, drafts, "
                       f"drafted and accepted tokens) and generated tokens")
            continue
        c = {"calls": sum(x["log_draft_calls"] for x in rows), "drafts": sum(x["log_gen_drafts"] for x in rows),
             "drafted": sum(x["log_drafted"] for x in rows), "generated": sum(x["predicted_n"] for x in rows),
             "accepted": sum(x["log_accepted"] for x in rows),
             "steps": sum(x["predicted_n"] - 1 - x["log_accepted"] for x in rows)}
        counts[arm] = c
        why += checks(arm, c)
    return {"verdict": "fail" if why else "pass", "reasons": why, "pilot": pilot.name,
            "commit": git.group(1) if git else None, "modified": int(git.group(2)) if git else None,
            "counts": counts}


def main(argv: list[str]) -> int:
    if argv[:1] == ["--require"]:
        if len(argv) != 4 or argv[2] != "--commit":
            print("usage: e_control.py --require PILOT_DIR --commit SHA")
            return 2
        pilot, sha = Path(argv[1]), argv[3]
        now, saved = control(pilot), read_json(pilot / VERDICT)
        why = []
        if saved is None:
            why.append(f"{pilot.name} has no {VERDICT}: run bench/e_control.py on it")
        elif saved != now:
            why.append(f"{VERDICT} is not what the records give now")
        if now["verdict"] != "pass":
            why.append("the control fails: " + "; ".join(now["reasons"]))
        if now["commit"] != sha:
            why.append(f"the pilot ran on commit {now['commit']}, this tree is {sha}")
        if now["modified"] != 0:
            why.append(f"the pilot ran with {now['modified']} modified tracked files")
        if why:
            print("refused: " + "; ".join(why))
            return 1
        print(f"pass {pilot} commit {sha}")
        return 0
    if len(argv) != 1:
        print("usage: e_control.py PILOT_DIR | --require PILOT_DIR --commit SHA")
        return 2
    pilot = Path(argv[0])
    v = control(pilot)
    (pilot / VERDICT).write_text(json.dumps(v, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Phase E positive control, {pilot.name}: {v['verdict']}")
    for arm, c in v["counts"].items():
        print(f"- {arm}: draft calls {c['calls']}, drafts {c['drafts']}, drafted {c['drafted']}, "
              f"generated {c['generated']}, accepted {c['accepted']}, steps {c['steps']}")
    for r in v["reasons"]:
        print(f"- fails: {r}")
    return 0 if v["verdict"] == "pass" else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
