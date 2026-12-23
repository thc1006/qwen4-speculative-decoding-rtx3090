"""Phase Q's plan as bench/run_d.sh reads it: the arms, the seed, the blocks, the fallback, the load
pilot's prompts and the harness's constants, imported from analysis/q_predictions.py,
bench/q_probe.py and Phase N's modules, never typed here (bench/Q_HARNESS.md, item 1).

    python3 bench/q_plan.py blocks [8x8 | 8x6 | 6x6]
        one line a block, `BLOCK ARM,ARM,...`, in run order, after checking that the square drawn
        with the seed is balanced (each arm once at each position, each ordered pair of arms
        adjacent once): the design the cascade chose (analysis/q_predictions.py), 8x8 by default:
        the eight arms in eight blocks, the same square's first six rows, or the six arms of the
        fallback (arms 7 and 8 dropped) in their own six-row square
    python3 bench/q_plan.py constants
        `NAME=VALUE` lines for the driver, unchecked (`blocks` is the check)
    python3 bench/q_plan.py arms
        one line an arm, `ARM SAMPLING SEED DRAFT_SAMPLING`: what each arm's name means
    python3 bench/q_plan.py pilot
        the load pilot's prompts, comma-separated: the prompt file's first PILOT_PROMPTS
    python3 bench/q_plan.py design
        8x8, 8x6 or 6x6: the design Phase Q's section registers, its one sentence "The design is
        A arms in B blocks", which analysis/q_predictions.py's cascade writes from the probe's
        data; refused while the section is absent (bench/Q_HARNESS.md, item 1)

Exits 1 with `REFUSED: ...` when any check fails.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import n_predictions as N  # noqa: E402
import q_predictions as Q  # noqa: E402

QP = Q.QP
RUN = "q1"
T1_SUFFIX = "-t1"
PROB_SUFFIX = "-prob"
SEED_SUFFIX = re.compile(r"-s([1-9][0-9]*)$")
BASE_SEED = 42                     # Phase N's body's seed, every arm's but a seed suffix's
ARMS = tuple(a for a, _ in Q.ARMS)
FALLBACK_ARMS = tuple(a for a in ARMS if a not in Q.FALLBACK_DROP)
PILOT_PROMPTS = N.PILOT_PROMPTS
PILOT_REPEATS = 2                  # each arm twice: the pilot's reproducibility check compares them


class Refused(SystemExit):
    def __init__(self, why: str):
        super().__init__(f"REFUSED: {why}")


def arm_spec(arm: str) -> dict:
    """What a Phase Q arm's name means: its Phase N arm (the build's and Qwen4's suffixes), its depth (0
    without speculation), its sampling (`t1` with the `-t1` suffix, else `t0`, Phase N's body), its seed and
    its draft sampling (`probabilistic` with `-prob`, an MTP arm's alone; else `greedy`, or None without
    speculation). The suffixes, outermost first: `-prob`, `-s<N>`, `-t1`; `-prob` and `-s<N>` need `-t1`."""
    name, prob, seed = arm, False, BASE_SEED
    if name.endswith(PROB_SUFFIX):
        name, prob = name[:-len(PROB_SUFFIX)], True
    m = SEED_SUFFIX.search(name)
    if m:
        name, seed = name[:m.start()], int(m.group(1))
    t1 = name.endswith(T1_SUFFIX)
    if t1:
        name = name[:-len(T1_SUFFIX)]
    if (prob or seed != BASE_SEED) and not t1:
        raise ValueError(f"{arm}: -prob and -s<N> need -t1")
    m = re.fullmatch(rf"(baseline|spec-mtpe-n([1-9]))-{N.BUILD_TAG}{re.escape(N.SUFFIX4)}", name)
    if not m:
        raise ValueError(f"{arm}: not Phase N's Qwen4 arm with Phase Q's suffixes")
    depth = int(m.group(2)) if m.group(2) else 0
    if prob and not depth:
        raise ValueError(f"{arm}: -prob is an MTP arm's")
    return {"n_arm": name, "depth": depth, "sampling": "t1" if t1 else "t0", "seed": seed,
            "draft_sampling": None if not depth else "probabilistic" if prob else "greedy"}


def body_fields(arm: str) -> dict:
    """The sampling fields a request of the arm sends: at t1 the file's defaults (bench/q_probe.py's T1) and
    the arm's seed; at t0 Phase N's body, temperature 0 and seed 42."""
    s = arm_spec(arm)
    out = {"temperature": 0.0, "seed": s["seed"]}
    if s["sampling"] == "t1":
        out = {**QP.T1, "seed": s["seed"]}
    return out


def balance_problems(rows: list[list[str]], arms) -> list[str]:
    bad = []
    n = len(arms)
    for a in arms:
        if sorted(r.index(a) for r in rows) != list(range(n)):
            bad.append(f"{a} takes positions {[r.index(a) for r in rows]}")
    adj = [(r[i], r[i + 1]) for r in rows for i in range(n - 1)]
    for a in arms:
        for b in arms:
            if a != b and adj.count((a, b)) != 1:
                bad.append(f"{a} before {b} {adj.count((a, b))} times")
    return bad


# llama.cpp's sampling switches a request of Phase Q names none of, each at its "off" value
# (common/common.h, common_params_sampling): /props must give these, so that nothing but the arm's body samples
OFF_DEFAULTS = {"repeat_penalty": 1.0, "presence_penalty": 0.0, "frequency_penalty": 0.0, "dry_multiplier": 0.0,
                "xtc_probability": 0.0, "typical_p": 1.0, "top_n_sigma": -1.0, "mirostat": 0}
PROPS_KEYS = ("temperature", "top_k", "top_p", "min_p", *OFF_DEFAULTS)


def props_problem(props: dict | None) -> str | None:
    """Why a server's /props defaults are not the file's sampling (bench/q_probe.py's T1) and llama.cpp's off
    switches (OFF_DEFAULTS), or None."""
    want = {**QP.T1, **OFF_DEFAULTS}
    p = props if isinstance(props, dict) else {}
    bad = []
    for k, v in want.items():
        try:
            if abs(float(p[k]) - float(v)) > 5e-4:
                bad.append(f"{k} {p[k]}")
        except (KeyError, TypeError, ValueError):
            bad.append(f"{k} {p.get(k)!r}")
    return f"its /props gives {', '.join(bad)}, not the registered defaults" if bad else None


DESIGNS = ("8x8", "8x6", "6x6")
DESIGN = re.compile(r"The design is (\d+) arms in (\d+) blocks")


def section(text: str | None = None) -> str:
    """Phase Q's section of PREREGISTRATION.md, its lines joined; empty when there is none. Refused when its
    heading is not analysis/q_predictions.py's HEADING exactly, when there are two, or when it names a probe
    summary under tests/ (a fixture's section is never the registration)."""
    text = (ROOT / N.PREREG).read_text(encoding="utf-8") if text is None else text
    heads = re.findall(r"^## Phase Q:.*$", text, re.M)
    if not heads:
        return ""
    if heads != [Q.HEADING]:
        raise Refused(f"Phase Q's section heading is {heads}, not analysis/q_predictions.py's {Q.HEADING!r} once")
    m = re.search(r"^## Phase Q:.*?(?=^## |\Z)", text, re.M | re.S)
    sec = re.sub(r"\s+", " ", m.group(0))
    if re.search(r"`summary\.json` \(sha256 `[0-9a-f]{64}`, in `tests/", sec):
        raise Refused("Phase Q's section names a probe summary under tests/: a fixture's, never the registration")
    return sec


def design(text: str | None = None) -> str:
    """The design Phase Q's section registers, by its one sentence."""
    sec = section(text)
    if not sec:
        raise Refused(f"{N.PREREG} has no `## Phase Q:` section: the design is registered after the probe")
    got = DESIGN.findall(sec)
    if len(got) != 1:
        raise Refused(f"Phase Q's section gives its design {len(got)} times, not once")
    d = "x".join(got[0])
    if d not in DESIGNS:
        raise Refused(f"Phase Q's section registers {got[0][0]} arms in {got[0][1]} blocks, not one of {', '.join(DESIGNS)}")
    return d


def blocks(design: str = "8x8") -> list[list[str]]:
    """The square drawn with the seed over the design's arms, checked balanced; 8x6 is the eight arms'
    square's first six rows (its position balance lost, as the memo's cascade states)."""
    if design not in DESIGNS:
        raise Refused(f"the design is one of {', '.join(DESIGNS)}, not {design!r}")
    arms = list(FALLBACK_ARMS if design == "6x6" else ARMS)
    sched = [list(r) for r in Q.schedule(arms)]
    if len(sched) != len(arms) or any(sorted(r) != sorted(arms) for r in sched):
        raise Refused(f"the square is not {len(arms)} blocks of the {len(arms)} arms each once")
    bad = balance_problems(sched, arms)
    if bad:
        raise Refused(f"the square drawn with seed {Q.SEED} is not balanced: {'; '.join(bad[:3])}")
    return sched[:Q.FALLBACK_BLOCKS] if design == "8x6" else sched


def pilot() -> list[str]:
    order = [json.loads(x)["tag"] for x in (ROOT / N.PROMPTS).read_text(encoding="utf-8").splitlines() if x.strip()]
    if len(order) < PILOT_PROMPTS:
        raise Refused(f"{N.PROMPTS} has {len(order)} prompts, not {PILOT_PROMPTS} or more")
    return order[:PILOT_PROMPTS]


def constants() -> dict:
    return {"SEED": Q.SEED, "ARMS": ",".join(ARMS), "FALLBACK_ARMS": ",".join(FALLBACK_ARMS),
            "BLOCKS": Q.BLOCKS, "FALLBACK_BLOCKS": Q.FALLBACK_BLOCKS, "BIN_SUFFIX": "-" + N.BUILD_TAG,
            "MODEL_SUFFIX": N.SUFFIX4, "T1_SUFFIX": T1_SUFFIX, "PROB_SUFFIX": PROB_SUFFIX, "BASE_SEED": BASE_SEED,
            "TEMPERATURE": QP.T1["temperature"], "TOP_K": QP.T1["top_k"], "TOP_P": QP.T1["top_p"],
            "MIN_P": QP.T1["min_p"], "CTX": 16384, "CAP": N.CAP, "HANG_S": N.HANG_S,
            "PILOT_PROMPTS": PILOT_PROMPTS, "PILOT_REPEATS": PILOT_REPEATS, "BUILD_COMMIT": N.BUILD_COMMIT,
            "BUILD_RECORD": N.BUILD_RECORD}


def main(argv: list[str]) -> int:
    if argv[:1] == ["blocks"] and len(argv) <= 2:
        for i, order in enumerate(blocks(argv[1] if len(argv) == 2 else "8x8"), 1):
            print(f"{i} {','.join(order)}")
        return 0
    if argv == ["constants"]:
        for k, v in constants().items():
            print(f"{k}={v}")
        return 0
    if argv == ["arms"]:
        for a in ARMS:
            s = arm_spec(a)
            print(f"{a} {s['sampling']} {s['seed']} {s['draft_sampling'] or '-'}")
        return 0
    if argv == ["pilot"]:
        print(",".join(pilot()))
        return 0
    if argv == ["design"]:
        print(design())
        return 0
    print("usage: q_plan.py blocks [8x8 | 8x6 | 6x6] | constants | arms | pilot | design", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
