"""Phase Q described after its results (PREREGISTRATION.md, "Phase Q results,
2026-12-25").

    python3 analysis/q_more.py results/q1_<stamp>

Over the counted requests analysis/q_report.py's `load` gives:

- each MTP arm of the default sampling over no speculation, four ways: the
  registered per-prompt geometric mean of decode rates, the same with prompt
  processing in each rate's time, all tokens over all decode time, and all
  tokens over all prompt and decode time; probabilistic over greedy drafts at
  depths 2 and 3, all tokens over all decode time; and each other MTP arm over
  depth 2 with greedy drafts, as R compares them, weighted the same way;
- the prompts at which an arm's text was no speculation's in every block,
  each arm's median response length, and the responses with no answer;
- the prompts at which an MTP arm was slower than no speculation, and at which
  probabilistic drafts were faster than greedy ones;
- depth 2 with greedy drafts over no speculation by kind of prompt, with the
  share of drafted tokens accepted, and how each prompt's gain goes with that
  share and with the baseline's response length;
- prompt processing times;
- the same arm's decode rate at the file's temperature over that at temperature
  0, each MTP arm's accepted share, and the accepted drafts llama-server counted
  past a response's last token;
- the card while requests ran (`telemetry.csv`), its slowdown flags by kind,
  its power limit in each arm-run's snapshots, and the VRAM temperature
  readings;
- within depth 3, the arm-runs with the software power cap flag in most samples
  against the others, with their graphics clocks, and the first arm-run, on a
  card not yet warm.

Nothing here is judged: these are descriptions written after the report was
first printed, and the registered verdicts and decision stand as
analysis/q_report.py gives them.
"""
from __future__ import annotations

import bisect
import csv
import json
import math
import re
import statistics as st
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import q_report as R  # noqa: E402

PROMPTS = ROOT / "bench" / "prompts" / "h_prompts.jsonl"
HOST_TZ = timezone(timedelta(hours=8))  # telemetry.csv's stamps are the host's local time, UTC+8
SW_POWER_CAP = 0x4
# nvidia-smi's clocks_event_reasons.active bits for a slowdown, by name
FLAGS = {0x8: "hardware slowdown", 0x20: "software thermal slowdown", 0x40: "hardware thermal slowdown",
         0x80: "hardware power brake"}
SLOWDOWNS = sum(FLAGS)
BASE, G1, G2, G3, P2, P3, T0 = 1, 3, 4, 5, 6, 7, 8
CAP = 2048  # n_predict
DEPTH = {G1: 1, G2: 2, G3: 3, P2: 2, P3: 3, T0: 2}
MTP = (G1, G2, G3, P2, P3)
NAME = {BASE: "no speculation", 2: "no speculation, seed 43", G1: "depth 1", G2: "depth 2", G3: "depth 3",
        P2: "depth 2, probabilistic", P3: "depth 3, probabilistic", T0: "depth 2, temperature 0"}


def decode_s(r: dict) -> float:
    return r["predicted_ms"]


def whole_s(r: dict) -> float:
    return r["prompt_ms"] + r["predicted_ms"]


class Run:
    def __init__(self, run_dir: Path):
        tab, self.blocks = R.load(run_dir)
        self.tab = tab
        self.tags = sorted({t for _, _, t in tab})
        self.dir = run_dir

    def rows(self, n: int) -> list[dict]:
        return [self.tab[(R.ARM[n], b, t)] for b in range(self.blocks) for t in self.tags]

    def per_prompt(self, a: int, b: int, time=decode_s) -> dict[str, float]:
        """{prompt: its mean over blocks of the log of arm a's rate over arm b's}, blocks holding both."""
        out = {}
        for t in self.tags:
            pairs = [(self.tab.get((R.ARM[a], x, t)), self.tab.get((R.ARM[b], x, t))) for x in range(self.blocks)]
            out[t] = st.mean(math.log((p["predicted_n"] / time(p)) / (q["predicted_n"] / time(q)))
                             for p, q in pairs if p and q)
        return out

    def geo(self, a: int, b: int, time=decode_s) -> float:
        return math.exp(st.mean(self.per_prompt(a, b, time).values()))

    def pooled(self, a: int, b: int, time=decode_s) -> float:
        rate = lambda n: sum(r["predicted_n"] for r in self.rows(n)) / sum(time(r) for r in self.rows(n))
        return rate(a) / rate(b)

    def accepted(self, rows: list[dict]) -> float:
        return sum(r["draft_n_accepted"] for r in rows) / sum(r["draft_n"] for r in rows)


def four_ways(run: Run) -> list[str]:
    out = ["## Over no speculation, four ways", "",
           "| arm | per prompt, decode (registered) | per prompt, with prompt time | all tokens over all decode time "
           "| all tokens over all prompt and decode time |", "|---|---|---|---|---|"]
    out += [f"| {NAME[n]} | {run.geo(n, BASE):.4f} | {run.geo(n, BASE, whole_s):.4f} | {run.pooled(n, BASE):.4f} | "
            f"{run.pooled(n, BASE, whole_s):.4f} |" for n in MTP]
    out += ["", f"Probabilistic over greedy drafts, all tokens over all decode time: {run.pooled(P2, G2):.4f} at "
            f"depth 2, {run.pooled(P3, G3):.4f} at depth 3.",
            "Over depth 2 with greedy drafts, all tokens over all decode time: "
            + "; ".join(f"{NAME[n]} {run.pooled(n, G2):.4f}" for n in MTP if n != G2) + "."]
    return out


def prompts(run: Run) -> list[str]:
    out = ["## Prompts", ""]
    for n in MTP:
        v = [math.exp(x) for x in run.per_prompt(n, BASE).values()]
        out.append(f"- {NAME[n]}: slower than no speculation at {sum(x < 1 for x in v)} of {len(v)} prompts; its "
                   f"gain from {min(v):.3f} to {max(v):.3f}, median {st.median(v):.3f}")
    for p, g in ((P2, G2), (P3, G3)):
        v = run.per_prompt(p, g)
        out.append(f"- {NAME[p]} faster than greedy drafts at {sum(x > 0 for x in v.values())} of {len(v)} prompts")
    return out


def responses(run: Run) -> list[str]:
    def same(n: int, t: str) -> bool:
        text = lambda r: (r["content"], r["reasoning_content"])
        return all(text(run.tab[(R.ARM[n], b, t)]) == text(run.tab[(R.ARM[BASE], b, t)]) for b in range(run.blocks))
    out = ["## The responses", "",
           "| arm | prompts with no speculation's text in every block | median response tokens |", "|---|---|---|"]
    out += [f"| {NAME[n]} | {'–' if n == BASE else sum(same(n, t) for t in run.tags)} | "
            f"{st.median(r['predicted_n'] for r in run.rows(n)):g} |" for n in (BASE, 2, *MTP, T0)]
    rows = [r for n in (BASE, 2, *MTP, T0) for r in run.rows(n)]
    empty = [r for r in rows if not r["content"]]
    assert all(r["finish_reason"] == "length" and r["predicted_n"] == CAP and r["reasoning_content"] for r in empty)
    per = [sum(not r["content"] for r in run.rows(n)) for n in (BASE, 2, *MTP, T0)]
    out += ["", f"Responses at the {CAP:,}-token cap: {sum(r['predicted_n'] == CAP for r in rows)} of {len(rows):,}. "
            f"Of them {len(empty)} gave no answer, all {CAP:,} tokens thinking: {min(per)} to {max(per)} per arm."]
    return out


def overcounts(run: Run) -> dict[int, int]:
    """Per MTP arm, the accepted draft tokens counted past each response's end.

    llama-server adds a step's accepted drafts to the count before it checks
    them for the end (server-context.cpp at 4897f0762), and caps a step's draft
    at the tokens left but one. A response of N tokens is one token from the
    prompt and, per draft call, its accepted drafts and one more, less whatever
    the last step held past the end: at the cap nothing, or a last plain step
    with no draft call; at an end-of-sequence token, at most one past the depth.
    """
    out = {}
    for n in (*MTP, T0):
        over = 0
        for r in run.rows(n):
            past = 1 + r["draft_n_accepted"] + r["log_draft_calls"] - r["predicted_n"]
            assert past in ((0, -1) if r["finish_reason"] == "length" else range(DEPTH[n] + 2)), (n, past)
            over += max(past - 1, 0)
        out[n] = over
    return out


def by_kind(run: Run) -> list[str]:
    kind = {json.loads(x)["tag"]: json.loads(x)["kind"]
            for x in PROMPTS.read_text(encoding="utf-8").splitlines() if x.strip()}
    gain = run.per_prompt(G2, BASE)
    acc = {t: run.accepted([run.tab[(R.ARM[G2], b, t)] for b in range(run.blocks)]) for t in run.tags}
    base_len = {t: math.log(run.tab[(R.ARM[BASE], 0, t)]["predicted_n"]) for t in run.tags}
    rows = []
    for k in set(kind[t] for t in run.tags):
        ts = [t for t in run.tags if kind[t] == k]
        rows.append((math.exp(st.mean(gain[t] for t in ts)), k, len(ts),
                     run.accepted([run.tab[(R.ARM[G2], b, t)] for t in ts for b in range(run.blocks)])))
    out = ["## Depth 2 with greedy drafts over no speculation, by kind of prompt", "",
           "| kind | prompts | per prompt, decode | drafted tokens accepted |", "|---|---|---|---|"]
    out += [f"| {k} | {n} | {g:.4f} | {a:.3f} |" for g, k, n, a in sorted(rows, reverse=True)]
    out += ["", "Over prompts, the correlation of the log of the gain with the accepted share is "
            f"{st.correlation([gain[t] for t in run.tags], [acc[t] for t in run.tags]):.4f}, and with the log of "
            f"the baseline's response length {st.correlation([gain[t] for t in run.tags], [base_len[t] for t in run.tags]):.4f}."]
    return out


def prompt_time(run: Run) -> list[str]:
    ms = {n: st.median(r["prompt_ms"] for r in run.rows(n)) for n in (BASE, *MTP)}
    mean = lambda n, t: st.mean(run.tab[(R.ARM[n], b, t)]["prompt_ms"] for b in range(run.blocks))
    return ["## Prompt processing", "",
            f"Median prompt tokens {st.median(r['prompt_n'] for r in run.rows(BASE)):g}. Median prompt time, ms: "
            + ", ".join(f"{NAME[n]} {ms[n]:.1f}" for n in ms) + ".",
            "Prompts whose mean prompt time is above no speculation's: "
            + ", ".join(f"{NAME[n]} {sum(mean(n, t) > mean(BASE, t) for t in run.tags)} of {len(run.tags)}"
                        for n in MTP) + "."]


def temperature(run: Run) -> list[str]:
    over = overcounts(run)
    return ["## The file's temperature and temperature 0", "",
            f"Depth 2 with greedy drafts, at the file's temperature over at temperature 0, per prompt, decode: "
            f"{run.geo(G2, T0):.4f}.",
            "Drafted tokens accepted: " + ", ".join(f"{NAME[n]} {run.accepted(run.rows(n)):.3f}"
                                                    for n in (*MTP, T0)) + ".", "",
            "Accepted drafts counted past a response's end, which llama-server's count holds: "
            + ", ".join(f"{NAME[n]} {k}" for n, k in over.items() if k) + "; the other MTP arms none. Without "
            "them: " + ", ".join(
                f"{NAME[n]} {(sum(r['draft_n_accepted'] for r in run.rows(n)) - k) / sum(r['draft_n'] for r in run.rows(n)):.3f}"
                for n, k in over.items() if k) + "."]


def card(run: Run) -> list[str]:
    rows = list(csv.reader((run.dir / "telemetry.csv").open(encoding="utf-8"), skipinitialspace=True))[1:]
    tel = [(datetime.strptime(x[0], "%Y/%m/%d %H:%M:%S.%f").replace(tzinfo=HOST_TZ).timestamp(), int(x[9], 16),
            float(x[4].split()[0]), float(x[6].split()[0]), int(x[7])) for x in rows]
    times = [x[0] for x in tel]
    flagged = [x for x in tel if x[1] & SLOWDOWNS]
    during: dict[int, tuple] = {}
    seen: dict[str, list] = {}
    capped: dict[tuple, float] = {}
    clock: dict[tuple, float] = {}
    starts: dict[tuple, float] = {}
    limit = vram = records = 0
    for (_, arm, block), rec in R.records(run.dir).items():
        records += 1
        limit += sum(bool(re.search(r"(?<![\d.])420\.00 W, 420\.00 W", str(rec.get(k)))) for k in
                     ("gpu_before", "gpu_after"))
        vram += sum(str(rec.get(k)).startswith("unavailable") for k in ("vram_temp_before", "vram_temp_after"))
        off = {s["instance"]: s["wall_offset"] for s in rec["servers"]}
        own: list = []
        for r in rec["rows"]:
            b, e = r["t_start"] + off[r["server_instance"]], r["t_end"] + off[r["server_instance"]]
            span = range(bisect.bisect_left(times, b), bisect.bisect_right(times, e))
            own.extend(tel[i] for i in span)
            starts.setdefault((arm, block), b)
            seen.setdefault(arm, []).extend(tel[i] for i in span)
            during.update({i: tel[i] for i in span if tel[i][1] & SLOWDOWNS})
        assert (arm, block) not in capped  # no arm-run was retried
        capped[(arm, block)] = sum(bool(x[1] & SW_POWER_CAP) for x in own) / len(own)
        clock[(arm, block)] = st.mean(x[2] for x in own)
    out = ["## The card while requests ran", "",
           "| arm | samples | at the power cap | mean W | mean graphics MHz | highest °C | slowdown samples |",
           "|---|---|---|---|---|---|---|"]
    for n in (BASE, 2, *MTP, T0):
        s = seen[R.ARM[n]]
        out.append(f"| {NAME[n]} | {len(s)} | {sum(bool(x[1] & SW_POWER_CAP) for x in s) / len(s):.1%} | "
                   f"{st.mean(x[3] for x in s):.0f} | {st.mean(x[2] for x in s):.0f} | {max(x[4] for x in s)} | "
                   f"{sum(bool(x[1] & SLOWDOWNS) for x in s)} |")
    def kinds(samples) -> str:
        return ", ".join(f"{name} {sum(bool(x[1] & bit) for x in samples)}" for bit, name in FLAGS.items()
                         if any(x[1] & bit for x in samples))
    hot = " and ".join(f"{x[4]}" for _, x in sorted(during.items()))
    out += ["", f"Samples with a slowdown flag while requests ran: {len(during)} ({kinds(during.values())}), at core "
            f"temperatures of {hot} °C. In the whole telemetry: {len(flagged)} of {len(tel)} samples "
            f"({kinds(flagged)})."]
    out += ["", power_cap(run, capped, clock), "", first_arm_run(run, tel, starts)]
    out += ["", f"Snapshots before and after each arm-run that read a 420 W power limit, enforced: {limit} of "
            f"{2 * records}. telemetry.csv records no power limit and no memory clock.",
            f"VRAM temperature readings that failed: {vram} of {2 * records}."]
    return out


def block_rate(run: Run, arm: str, b: int, t: str) -> float:
    r = run.tab[(arm, b, t)]
    return math.log(r["predicted_n"] / decode_s(r))


def power_cap(run: Run, capped: dict[tuple, float], clock: dict[tuple, float]) -> str:
    """Within each depth-3 arm, the arm-runs with the software power cap flag in
    over half of their samples while requests ran, against the arm's others: the
    mean over prompts of each arm-run's log rate less the prompt's mean. Then the
    range of the depth-3 arm-runs' mean graphics clocks while requests ran."""
    words = []
    for n in (G3, P3):
        arm = R.ARM[n]
        mean = {t: st.mean(block_rate(run, arm, b, t) for b in range(run.blocks)) for t in run.tags}
        eff = [st.mean(block_rate(run, arm, b, t) - mean[t] for t in run.tags) for b in range(run.blocks)]
        hi = [b for b in range(run.blocks) if capped[(arm, b)] > 0.5]
        lo = [b for b in range(run.blocks) if b not in hi]
        gap = math.exp(st.mean(eff[b] for b in hi) - st.mean(eff[b] for b in lo)) - 1
        words.append(f"{'greedy' if n == G3 else 'probabilistic'} drafts {len(hi)} of {run.blocks} arm-runs, "
                     f"{100 * gap:+.3f} %")
    mhz = [clock[(R.ARM[n], b)] for n in (G3, P3) for b in range(run.blocks)]
    return ("Arm-runs of depth 3 with the software power cap flag in over half of their samples while requests "
            "ran, and their decode rate against the same arm's other arm-runs, prompt by prompt: "
            + "; ".join(words) + f". Every depth-3 arm-run's mean graphics clock while requests ran was "
            f"{min(mhz):.1f} to {max(mhz):.1f} MHz.")


def first_arm_run(run: Run, tel: list, starts: dict[tuple, float]) -> str:
    """The card's core temperature in the last telemetry sample before each
    arm-run's first request (the load warms it by a few degrees), and the first
    arm-run's first ten prompts, and all of them, against the same arm's other
    blocks."""
    order = sorted(starts, key=starts.get)
    times = [x[0] for x in tel]
    temp = [tel[bisect.bisect_right(times, starts[k]) - 1][4] for k in order]
    arm, b0 = order[0]
    assert b0 == 0
    tags = [r["tag"] for r in R.records(run.dir)[("sq1", arm, 0)]["rows"]]

    def fast(of: list) -> float:
        return math.exp(st.mean(block_rate(run, arm, 0, t) - st.mean(block_rate(run, arm, b, t)
                                                                     for b in range(1, run.blocks)) for t in of)) - 1
    name = NAME[next(n for n in NAME if R.ARM[n] == arm)]
    return (f"Before the first request of the first arm-run ({name}), the last telemetry sample read the core at "
            f"{temp[0]} °C; before those of the other {len(temp) - 1} arm-runs, {min(temp[1:])} to {max(temp[1:])} °C. "
            f"The first arm-run's first ten prompts ran {100 * fast(tags[:10]):+.2f} % against the same arm's other "
            f"blocks, and its {len(tags)} prompts {100 * fast(tags):+.2f} %.")


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    run = Run(Path(argv[1]))
    out = [f"# Phase Q, {run.dir.name}: described after the results", "",
           f"{len(run.tab)} counted requests, {len(run.tags)} prompts, {run.blocks} blocks. Nothing here is judged.", ""]
    for part in (four_ways, prompts, responses, by_kind, prompt_time, temperature, card):
        out += part(run) + [""]
    print("\n".join(out).rstrip())
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
