"""Numbers the Phase B results quote that the registered reading (b_report.py)
does not print. Written after the run; descriptive only.

    python3 analysis/b_extra.py results/b_<stamp>

- Each failed attempt: its CUDA error, where it was caught, and the kernel's
  Xid lines within two seconds of its end.
- The run's first invocation, which started cooler than every other.
- pp512 repetitions more than 10 % below their invocation's median.
- pp512 retention at 16384 and 32768, round by round.
- The power cap: the share of busy samples with the software power cap active.
- How the waits between invocations ended.
"""
from __future__ import annotations

import csv
import datetime as dt
import json
import re
import statistics as st
import sys
from pathlib import Path


def tag(r):
    return f"{int(r['seq']):03d}_r{r['round']}_p{r['pos']}_{r['name']}_a{r['attempt']}"


def main(run: Path) -> int:
    rows = list(csv.DictReader((run / "index.tsv").open(), delimiter="\t"))
    env = (run / "env.txt").read_text()
    tz = dt.datetime.strptime(re.search(r"^date: \S+([+-]\d\d:\d\d)$", env, re.M).group(1).replace(":", ""),
                              "%z").tzinfo
    ts = lambda s: dt.datetime.fromisoformat(s).timestamp()  # noqa: E731
    print(f"# Phase B, further description, {run.name}")

    print("\n## Failed attempts")
    klog = (run / "kernel.log").read_text().splitlines()
    for r in rows:
        if r["valid"] == "yes":
            continue
        err = (run / f"{tag(r)}.err").read_text().splitlines()
        what = next((x.strip() for x in err if x.startswith("CUDA error")), "no CUDA error line")
        where = next((x.strip() for x in err if "in function" in x), "")
        where = re.sub(r" at .*/", " at ", where)
        end = ts(r["end"])
        xids = []
        for ln in klog:
            m = re.match(r"(\S+) .*NVRM: Xid \(PCI:[^)]*\): (\d+),", ln)
            if m and abs(ts(m.group(1)) - end) <= 2:
                xids.append(m.group(2))
        retry = next((x for x in rows if x["round"] == r["round"] and x["name"] == r["name"]
                      and x["attempt"] == "2"), None)
        print(f"- {tag(r)}: rc {r['rc']}; {what}; {where}; Xid {', '.join(xids) or 'none'}; "
              f"run again: {'counted' if retry and retry['valid'] == 'yes' else 'no'}")

    def jl(r):
        return {("pp" if x["n_prompt"] else "tg"): x for x in
                map(json.loads, (run / f"{tag(r)}.jsonl").read_text().splitlines())}

    ok = [r for r in rows if r["valid"] == "yes"]
    first = next(r for r in ok if r["seq"] == "1")
    same = [r for r in ok if r["name"] == first["name"] and r is not first]
    print(f"\n## The first invocation ({first['name']}, started at {first['temp_start']} °C; the others of "
          f"its condition at {', '.join(sorted({r['temp_start'] for r in same}))} °C)")
    for t in ("pp", "tg"):
        a = jl(first)[t]["avg_ts"]
        b = st.mean(jl(r)[t]["avg_ts"] for r in same)
        print(f"- {t}: {a:.1f} against {b:.1f} in the other rounds, {100 * (a / b - 1):+.1f} %")

    print("\n## pp512 repetitions more than 10 % below their invocation's median")
    n = slow = 0
    where = []
    for r in ok:
        s = jl(r)["pp"]["samples_ts"]
        med = st.median(s)
        n += len(s)
        for i, x in enumerate(s):
            if x < 0.9 * med:
                slow += 1
                where.append(f"{r['name']} r{r['round']} rep {i + 1} ({x / med:.3f})")
    print(f"- {slow} of {n}: {'; '.join(where)}")

    print("\n## pp512 retention at 16384 and 32768, round by round (mean of repetitions)")
    print("| K/V | round | 16384 | 32768 |")
    print("|---|---|---|---|")
    for kv in ("q8_0", "f16"):
        for k in sorted({r["round"] for r in ok}, key=int):
            v = {r["name"]: jl(r)["pp"]["avg_ts"] for r in ok if r["round"] == k}
            z = v[f"d0_{kv}"]
            print(f"| {kv} | {k} | {v[f'd16384_{kv}'] / z:.4f} | {v[f'd32768_{kv}'] / z:.4f} |")

    tele = []
    with (run / "telemetry.csv").open() as fh:
        rd = csv.reader(fh)
        head = [h.strip() for h in next(rd)]
        for x in rd:
            d = dict(zip(head, (y.strip() for y in x)))
            try:
                t = dt.datetime.strptime(d["timestamp"], "%Y/%m/%d %H:%M:%S.%f").replace(tzinfo=tz).timestamp()
                tele.append((t, float(d["utilization.gpu [%]"].split()[0]),
                             int(d["clocks_event_reasons.active"], 16), float(d["temperature.gpu"])))
            except (KeyError, ValueError):
                continue
    print("\n## Busy samples (utilisation >= 50 %) with the software power cap active, by condition")
    for name in sorted({r["name"] for r in ok}, key=lambda c: (c.split("_", 1)[1], int(c.split("_")[0][1:]))):
        w = [x for r in ok if r["name"] == name for x in tele
             if ts(r["start"]) <= x[0] <= ts(r["end"]) and x[1] >= 50]
        print(f"- {name}: {sum(1 for x in w if x[2] & 0x4)} of {len(w)}")

    print("\n## The waits between invocations")
    ref = int(re.search(r"within (\d+) C of (\d+) C", env).group(2)) + int(re.search(r"within (\d+) C", env).group(1))
    gaps = []
    for a, b in zip(rows, rows[1:]):
        gaps.append((ts(b["start"]) - ts(a["end"]), b["temp_start"]))
    capped = sum(1 for g, _ in gaps if g >= 85)
    print(f"- {len(gaps)} waits; median {st.median(g for g, _ in gaps):.0f} s, longest {max(g for g, _ in gaps):.0f} s; "
          f"{capped} reached the 90 s limit; the next invocation started at or below {ref} °C in "
          f"{sum(1 for _, t in gaps if t.isdigit() and int(t) <= ref)} of {len(gaps)}")
    return 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1])))
