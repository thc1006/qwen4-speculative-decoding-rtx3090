#!/usr/bin/env python3
"""Phase W's registration: whether the draft depths' rates move apart when the core or the memory clock changes.

    python3 analysis/w_predictions.py              the figures, committed as analysis/w_predictions_output.md
    python3 analysis/w_predictions.py --section    PREREGISTRATION.md's Phase W section

On the second host, with its core and memory clocks locked at each of four pairs, seven arms of Phase S's kind run
one request at a time on 40 of Phase S's prompts (bench/w_prompts.py), four rounds. The conditions, schedule,
comparisons, rules and predictions are here; bench/w_run.py and analysis/w_report.py read them from this file.
Standard library only.
"""
from __future__ import annotations

import math
import random
import re
import sys
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import g_predictions as GP  # noqa: E402
import n_predictions as NP  # noqa: E402
import p_predictions as PP  # noqa: E402
import t_predictions as T  # noqa: E402

# ------------------------------------------------------------------ the conditions and the arms ----
CLOCKS = ((1695, 9501), (1200, 9501), (1695, 5001), (1200, 5001))     # (core, memory) MHz, both locked
REF = CLOCKS[0]
ON_DEPTHS = (0, 1, 2, 3, 4)                           # 0: no speculation
OFF_DEPTHS = (2, 3)                                   # thinking off checks depth 3 against depth 2 alone
ROUNDS = 4                                            # one session a round, each with the four clock pairs
SEED = 20270101
T_RUN = "results/t1_20261231_141350"                  # the second host's run whose manifest this one's is checked against
PROMPTS = "bench/prompts/w_prompts.jsonl"
PROMPTS_SHA = "3192d0994b209b1220e1b49d7a8e3e22f4a8a4d27dc591065910a0e21d5c9fb1"
N_PROMPTS = 40


def arm(depth: int, think: bool = True) -> str:
    return NP.arm("qwen4", depth) + ("" if think else PP.THINK_OFF)


ARMS = tuple(arm(d) for d in ON_DEPTHS) + tuple(arm(d, False) for d in OFF_DEPTHS)


def clock_name(clock: tuple[int, int]) -> str:
    return f"g{clock[0]}m{clock[1]}"


def clock_text(clock: tuple[int, int]) -> str:
    return f"core {clock[0]} MHz, memory {clock[1]} MHz"


# ------------------------------------------------------------------ the schedule ----
@lru_cache(maxsize=None)
def schedule(seed: int = SEED) -> tuple[dict, ...]:
    """Every block in the order it runs: round 1 to ROUNDS, the four clock pairs in each. A round's order of the
    pairs is a row of the 4 x 4 Williams square, the rows shuffled. A block's order of the seven arms is a row of
    the two 7 x 7 Williams squares (14 rows), shuffled, the first two of them used again for the 15th and 16th."""
    rng = random.Random(seed)
    clock_rows = GP.williams(len(CLOCKS))
    rng.shuffle(clock_rows)
    arm_rows = GP.williams(len(ARMS))
    rng.shuffle(arm_rows)
    blocks = ROUNDS * len(CLOCKS)
    arm_rows = (arm_rows + arm_rows)[:blocks]
    out = []
    for r in range(ROUNDS):
        for k, i in enumerate(clock_rows[r]):
            out.append({"round": r + 1, "block": k + 1, "clock": CLOCKS[i],
                        "arms": tuple(ARMS[j] for j in arm_rows[len(out)])})
    return tuple(out)


def block(rnd: int, k: int) -> dict:
    return next(x for x in schedule() if (x["round"], x["block"]) == (rnd, k))


# ------------------------------------------------------------------ the comparisons and their rules ----
# (thinking, depth): that depth against depth 2 of the same thinking, at a clock pair against the reference pair
PAIRS = tuple((True, d) for d in ON_DEPTHS if d != 2) + tuple((False, d) for d in OFF_DEPTHS if d != 2)
COMPARISONS = tuple((c, think, d) for c in CLOCKS if c != REF for think, d in PAIRS)
LEVEL = 1 - 0.05 / len(COMPARISONS)                   # two-sided, Bonferroni over every comparison
BAND = 0.01                                           # a change in the ratio of depths that matters
MIN_ROUNDS = 3                                        # rounds a prompt needs, of 4, with all four requests
MAX_SHORT = 6                                         # prompts short of them that a comparison may have
KN_MIN = 12                                           # counted requests an arm and prompt needs, of 16
KN_SHARE = PP.KN_SHARE                                # of the arm-prompt pairs that may differ in their text
CLOCK_SHARE = 0.01                                    # of a block's samples under load, at another clock
# the load pilot's floors of accepted over drafted tokens: Phase S's at depths 1 to 3 (its section's sentence), and at
# depth 4 depth 3's times depth 3's over depth 2's, which S did not measure
FLOORS = {1: 0.341, 2: 0.256, 3: 0.191}
FLOORS[4] = FLOORS[3] * FLOORS[3] / FLOORS[2]
RETRIES = 2                                           # further attempts of an arm-run that did not finish


def verdict(lo: float, hi: float) -> str:
    """From the interval of the change on the log scale."""
    band = math.log(1 + BAND)
    if -band < lo and hi < band:
        return "not clearly changed"
    if lo > band:
        return "changed, higher"
    if hi < -band:
        return "changed, lower"
    return "undecided"


# ------------------------------------------------------------------ the second host ----
# the host of Phase T: its kernel, driver, power limit, CPUs and interference rules are that registration's
ROOT_DIR = "/var/tmp/qwen4w"
HOME_DIR = f"{ROOT_DIR}/home"
STOP_FILE = "/var/tmp/qwen4w-stop"
KERNEL_LOG_CMD = T.KERNEL_LOG_CMD
CRASH_GATE = T.CRASH_GATE
SERVER_CPUS, CLIENT_CPUS, SAMPLER_CPU, S_SERVER_CPUS = T.SERVER_CPUS, T.CLIENT_CPUS, T.SAMPLER_CPU, T.S_SERVER_CPUS
TEARDOWN_HEADROOM_MIB = T.TEARDOWN_HEADROOM_MIB
BUILD_RECORD = "docs/builds/4897f0762-second-host-w.PROVENANCE.txt"
BUILD_RECORD_SHA = "2447b04a432049649c0f8da217511d514ad2c700f9581155a15c73af30706a75"
ORDERING = ("Phase W's blocks: one runner invocation a block, the seven arms in the block's registered order, one "
            "repeat")

# ------------------------------------------------------------------ predictions ----
# Phase K's report: each arm's rate at 220 W over its rate at 420 W, and the SM clock it ran at under each
K_REPORT = "analysis/k_report_k1_20261214_155230.md"
K_ARMS = {0: "no speculation", 1: "depth 1", 2: "depth 2", 3: "depth 3"}


@lru_cache(maxsize=None)
def k_elasticity() -> dict[int, float]:
    """Per depth, ln(rate at 220 W / rate at 420 W) / ln(its SM clock at 220 W / at 420 W), from Phase K's report:
    the memory clock was 9501 MHz at both."""
    text = (ROOT / K_REPORT).read_text(encoding="utf-8")
    board = text.split("| limit, W | arm | power, W |", 1)[1]           # the first: the decode windows

    def one(pattern: str, where: str) -> float:
        found = re.findall(pattern, where, re.M)
        if not found:
            raise SystemExit(f"{K_REPORT}: no line {pattern!r}")
        return float(found[0])

    out = {}
    for d, name in K_ARMS.items():
        rate = one(rf"^\| {name} at 220 W against 420 W \| ([\d.]+) ", text)
        at = {w: one(rf"^\| {w} \| {name} \|(?:[^|]*\|){{9}} ([\d.]+) \|", board) for w in (220, 420)}
        out[d] = math.log(rate) / math.log(at[220] / at[420])
    return out


def predicted_change(depth: int, core: int) -> float:
    """Depth `depth` over depth 2 at core clock `core` against the reference core clock, by Phase K's elasticities."""
    e = k_elasticity()
    return math.exp((e[depth] - e[2]) * math.log(core / REF[0]))


def predictions() -> list[str]:
    low = CLOCKS[1]
    p = {d: predicted_change(d, low[0]) for d in (0, 1, 3)}
    return [
        f"At {clock_text(low)}, thinking on, no speculation against depth 2 is changed, lower (about "
        f"{(p[0] - 1) * 100:+.1f} %); depth 1 is not clearly changed (about {(p[1] - 1) * 100:+.1f} %); depth 3 is "
        f"changed, higher (about {(p[3] - 1) * 100:+.1f} %).",
        f"At {clock_text(low)}, depth 4 against depth 2 with thinking on, and depth 3 against depth 2 with thinking "
        f"off, each has an estimate above 1.",
        "At both clock pairs with memory at 5001 MHz, thinking on, depth 3 and depth 4 against depth 2 each rise by "
        "no more than 1 % (the estimate).",
        "Each arm's response to each prompt has the same text in every round and at every clock pair.",
    ]


def figures() -> list[str]:
    e = k_elasticity()
    out = ["# Phase W's figures", "",
           f"Phase K's report ({K_REPORT}): each arm's rate elasticity to the SM clock, the memory clock at 9501 MHz.",
           "", "| depth | elasticity |", "|---|---|"]
    out += [f"| {K_ARMS[d]} | {e[d]:.3f} |" for d in K_ARMS]
    out += ["", f"Predicted change of each depth against depth 2 at core {CLOCKS[1][0]} against {REF[0]} MHz:", ""]
    out += [f"- {K_ARMS[d]}: {(predicted_change(d, CLOCKS[1][0]) - 1) * 100:+.2f} %" for d in (0, 1, 3)]
    out += ["", "## The schedule", "", "| round | block | clock pair | arms in order |", "|---|---|---|---|"]
    out += [f"| {x['round']} | {x['block']} | {clock_name(x['clock'])} | {', '.join(x['arms'])} |" for x in schedule()]
    return out


def section() -> str:
    """PREREGISTRATION.md's Phase W section."""
    e = k_elasticity()
    comparisons = len(COMPARISONS)
    floors = ", ".join(f"{FLOORS[d]:.3f} at depth {d}" for d in (1, 2, 3))
    out = [
        "## Phase W: draft depth across the card's clocks (registered before the run)",
        "",
        "Registered before any Phase W load pilot or run. On the second host, before this was committed, llama.cpp had "
        "been built for this phase and the model file checked there against its sha256, and each of the four clock "
        "pairs below had been locked once under a CUDA test load that is not llama.cpp; no Phase W arm had been started "
        "there. `python3 analysis/w_predictions.py --section` prints this section whole. Any later revision is listed "
        "at the end of this section with what had run by then.",
        "",
        "**Why.** In Phase K, on the study host, a lower power limit lowered the card's SM clock by a different amount "
        "for each depth, and per unit of clock depth 3's rate moved least and no speculation's most "
        f"(elasticities {e[3]:.3f} and {e[0]:.3f}; depth 1's {e[1]:.3f}, depth 2's {e[2]:.3f}). A power limit moves the "
        "clock the card picks; Phase W locks the clocks instead and asks whether the depths' rates, against depth 2's, "
        "change with the core clock or with the memory clock.",
        "",
        "**The second host.** Phase T's: its card, driver (580.196.07), kernel (7.0.0-44-generic), 350 W power limit, "
        "clock offsets of 0, a desktop session, and other people who use it.",
        "",
        "**Clock pairs.** Core and memory clock both locked with `nvidia-smi -lgc` and `-lmc` before each block and "
        "unlocked after it:",
        "",
        "| pair | core, MHz | memory, MHz | |",
        "|---|---|---|---|",
    ]
    out += [f"| {clock_name(c)} | {c[0]} | {c[1]} | {'the reference' if c == REF else ''} |" for c in CLOCKS]
    out += [
        "",
        "Under the test load each pair held in every sample, and the card drew 147 to 254 W, below the limit.",
        "",
        f"**Arms.** Seven, one request at a time, at temperature 0 and seed 42, at most {NP.CAP:,} tokens: with "
        "thinking on no speculation and `draft-mtp` at depths 1, 2, 3 and 4, and with thinking off depths 2 and 3. "
        "The model file and its two splits, llama.cpp's commit and every other flag and request field are Phase S's "
        "for one request in flight.",
        "",
    ]
    out += [f"{i + 1}. `{a}`" for i, a in enumerate(ARMS)]
    out += [
        "",
        f"**Prompts.** {N_PROMPTS} of Phase S's 100: of each of its ten kinds, the four with the lowest order key "
        "among those whose response had at least 32 tokens in every arm of Phase S's judged run and of Phase T's run. "
        f"`bench/w_prompts.py` writes `{PROMPTS}` (sha256 `{PROMPTS_SHA}`).",
        "",
        "**The build.** llama.cpp at Phase T's commit, built on the second host again for this phase; its record is "
        f"`{BUILD_RECORD}` (sha256 `{BUILD_RECORD_SHA}`).",
        "",
        f"**Schedule.** {ROUNDS} rounds. A round is one session of four blocks, one for each clock pair, in the order "
        "of a row of the 4 x 4 Williams square, the rows shuffled; each block runs the seven arms once each, in one "
        "invocation of the runner, in the order of a row of the two 7 x 7 Williams squares, shuffled, two of the 14 "
        f"rows used twice (seed {SEED}). `analysis/w_predictions_output.md` lists all 16 blocks.",
        "",
        "**A block** runs in a systemd unit of its own, filled in by `bench/w_units.py` from the schedule. Its root "
        "commands note and stop the daily package timers, remove the boot service's clock locks and set the block's; "
        "the driver runs as an ordinary account with `NoNewPrivileges`; whatever happens, the unit then removes the "
        "locks, restarts the boot service and starts the timers again. The units of a session start one after the "
        "other, so a stopped block ends the session. Before a session a root timer is set which, after 8 hours, removes "
        "the locks and restarts the boot service whether or not a unit did.",
        "",
        "**Interference.** Phase T's rules, with the block's core and memory clocks in place of the memory clock's "
        "(more than half of 300 or more samples under load at other clocks stops the block; more than 1 % of a "
        f"block's voids it) and the stop file `{STOP_FILE}`.",
        "",
        "**The operator.** From the start of a session's first block to the end of its last, the operator's machine "
        "opens no SSH connection to the second host. Afterwards the operator's logs are read for this and "
        "`ACTIVITY.txt` in the session's directory says, on one line, `SSH connections to the second host from the "
        "driver's start to its end: N`; the report prints nothing without it, and a session with N above 0 does not "
        "count.",
        "",
        "**What counts.** A request counts under Phase S's rules for a streamed request with one in flight, sent with "
        "its arm's thinking, with at least 32 predicted tokens and ended by itself or by the token cap, and with "
        "thinking off no reasoning text. An arm-run counts under Phase S's checks of one (the server's argv, build, "
        "libraries and warm-up, one request in flight, every prompt answered once) and records its block. An arm-run "
        f"that crashed or left no record runs again in its block, up to {RETRIES} times; the first attempt that counts "
        "is the arm-run.",
        "",
        "**Blocks and sessions that do not pass.** A block does not pass when the driver stopped it, an interference "
        "rule broke, its manifest or a retry's differs from Phase T's judged run's anywhere but where this phase's "
        "values go, its build, files or prompts are not the registered ones, its arms did not run in its order, its "
        "kernel log holds an Xid or could not be read, it lacks its completion mark or the card's state after it, or "
        "an arm has no counted arm-run. A round is read from its "
        "first session, by time, whose four blocks pass; a round with none is run again as a whole session. Every "
        "session and every pilot is published.",
        "",
        "**Load pilot.** Before the run, at the reference pair, each of the seven arms once with the run's argv and "
        "request bodies, sent the first 2 prompts of Phase H's file. Its control is Phase T's for these arms: the "
        "card at offsets 0 and 350 W before and after it, each depth-n server logging n_max n, each MTP arm "
        f"accepting at least {floors}, and {FLOORS[4]:.3f} at depth 4 (depth 3's floor times depth 3's over "
        "depth 2's, which Phase S did not give), each server's peak memory at least 512 MiB under the card's, no "
        "interference, a sample in which NVML's per-process reading gives a server of the run 50 % or more, and a "
        "median of other processes' cores over 60 s windows of at most 0.5. Phase S's rules on a failed pilot, a "
        "crash and a hang apply. Every block starts only from a passing pilot at its commit, or at an ancestor of "
        "it that differs in this file alone, and takes its CPU baseline from it.",
        "",
        f"**Comparisons.** {comparisons}: at each of the three pairs other than {clock_name(REF)}, depths 0, 1, 3 and "
        "4 against depth 2 with thinking on, and depth 3 against depth 2 with thinking off. For each prompt and round, "
        "y is ln(r_d / r_2) at the pair less ln(r_d / r_2) at the reference pair, r the server's decode rate "
        "(predicted tokens over predicted time). The estimate is Phase H's over prompts and rounds, with "
        f"{LEVEL * 100:.2f} % intervals (two-sided, 0.05 over the {comparisons}). A prompt gives y for a round when "
        f"all four of its requests count, and needs y in {MIN_ROUNDS} of the {ROUNDS} rounds; a comparison with more "
        f"than {MAX_SHORT} prompts short of that is not judged.",
        "",
        "| interval | verdict |",
        "|---|---|",
        "| entirely within 1 % of no change | not clearly changed |",
        "| entirely above +1 % | changed, higher |",
        "| entirely below -1 % | changed, lower |",
        "| anything else | undecided |",
        "",
        f"**Known negative.** An arm and prompt with at least {KN_MIN} of its {ROUNDS * len(CLOCKS)} requests counted "
        "is judged, and differs when their texts are not all the same. More than 1 % of judged pairs differing: no "
        "comparison is judged.",
        "",
        "**Also reported, with no verdict.** Each arm's rate at each pair, the fastest depth with thinking on at each "
        "pair, and the card's power and temperature under load.",
        "",
        "**Predictions.** Guesses from Phase K's elasticities, measured on the study host; no verdict depends on "
        "them. With 4 rounds a change near 1 % may come out undecided.",
        "",
    ]
    out += [f"{i + 1}. {p}" for i, p in enumerate(predictions())]
    out += [
        "",
        "**What the README says.** For this host and these prompts: which comparisons changed and by how much, which "
        "did not clearly change and which stayed undecided, and the fastest depth at each pair. The README's "
        "recommended setting is not changed by this phase.",
        "",
    ]
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv not in ([], ["--section"]):
        print(__doc__, file=sys.stderr)
        return 2
    print(section() if argv else "\n".join(figures()), end="" if argv else "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
