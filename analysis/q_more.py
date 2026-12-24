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
- the prompts at which an arm's text was no speculation's in every block, and
  each arm's median response length;
- the prompts at which an MTP arm was slower than no speculation, and at which
  probabilistic drafts were faster than greedy ones;
- depth 2 with greedy drafts over no speculation by kind of prompt, with the
  share of drafted tokens accepted, and how each prompt's gain goes with that
  share and with the baseline's response length;
- prompt processing times;
- the same arm's decode rate at the file's temperature over that at temperature
  0, and each MTP arm's accepted share;
- the card while requests ran (`telemetry.csv`), its slowdown flags by kind,
  its power limit in each arm-run's snapshots, and the VRAM temperature
  readings.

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
    return ["## The file's temperature and temperature 0", "",
            f"Depth 2 with greedy drafts, at the file's temperature over at temperature 0, per prompt, decode: "
            f"{run.geo(G2, T0):.4f}.",
            "Drafted tokens accepted: " + ", ".join(f"{NAME[n]} {run.accepted(run.rows(n)):.3f}"
                                                    for n in (*MTP, T0)) + "."]


def card(run: Run) -> list[str]:
    rows = list(csv.reader((run.dir / "telemetry.csv").open(encoding="utf-8"), skipinitialspace=True))[1:]
    tel = [(datetime.strptime(x[0], "%Y/%m/%d %H:%M:%S.%f").replace(tzinfo=HOST_TZ).timestamp(), int(x[9], 16),
            float(x[4].split()[0]), float(x[6].split()[0]), int(x[7])) for x in rows]
    times = [x[0] for x in tel]
    flagged = [x for x in tel if x[1] & SLOWDOWNS]
    during: dict[int, tuple] = {}
    seen: dict[str, list] = {}
    limit = vram = records = 0
    for (_, arm, _), rec in R.records(run.dir).items():
        records += 1
        limit += sum(bool(re.search(r"(?<![\d.])420\.00 W, 420\.00 W", str(rec.get(k)))) for k in
                     ("gpu_before", "gpu_after"))
        vram += sum(str(rec.get(k)).startswith("unavailable") for k in ("vram_temp_before", "vram_temp_after"))
        off = {s["instance"]: s["wall_offset"] for s in rec["servers"]}
        for r in rec["rows"]:
            b, e = r["t_start"] + off[r["server_instance"]], r["t_end"] + off[r["server_instance"]]
            span = range(bisect.bisect_left(times, b), bisect.bisect_right(times, e))
            seen.setdefault(arm, []).extend(tel[i] for i in span)
            during.update({i: tel[i] for i in span if tel[i][1] & SLOWDOWNS})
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
    out += ["", f"Snapshots before and after each arm-run that read a 420 W power limit, enforced: {limit} of "
            f"{2 * records}. telemetry.csv records no power limit and no memory clock.",
            f"VRAM temperature readings that failed: {vram} of {2 * records}."]
    return out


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
