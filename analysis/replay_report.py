"""The prefill-only replay's crash counts (bench/prefill_replay.py). Diagnostic.

    python3 analysis/replay_report.py RUN_DIR [RUN_DIR ...] > report.md

RUN_DIR is a directory bench/run_replay.sh wrote (results/diag/xid_replay_*).
Several directories are pooled by condition: the condition is the set of
settings a run's rows carry (arm, -ub, a preceding decode, CUDA_LAUNCH_BLOCKING,
GGML_CUDA_DISABLE_GRAPHS, thermal mode, a locked clock, and the clock offsets:
as booted, +100 and +800, or zeroed by --zero-offsets), so two runs under one
condition add up and a run under another stays apart. A row without
`offsets_zeroed` ran with the offsets as booted: before the option existed,
every run did.

Scored rows are the prefill-only requests. A failure is a request whose server
died or logged a CUDA error (`crash`) or did not answer within the timeout
and was stopped (`hang`); intervals are exact (Clopper-Pearson) 95 % binomial
intervals. A row's batches are computed from its prompt tokens (the server's
log, else its answer, else the fitting) and its condition's -ub, as the server
cuts them (`server_segments` in bench/prefill_replay.py): at the user
message's start, and 4 + ub and 4 tokens before the end. Rows are counted by
the prompt's main chunk at the default -ub (the same prompts in every column)
and by the largest batch at the row's own -ub; a failure also by the batch the
server had logged starting when it failed. Completed rows whose logged starts
differ from the computed cuts are counted in a note.

Telemetry (telemetry.csv, 1 s, nvidia-smi's local timestamps) is read in this
process's time zone; run the report on the host that ran the replay, or with
TZ set to its zone.
"""
from __future__ import annotations

import bisect
import collections
import importlib.util
import json
import math
import re
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FAILURES = ("crash", "hang")
DANGER = (165, 220)        # the main chunks, at the default -ub, of the six prompts every crash came at
K_RANGE = range(-3, 13)    # seconds around a request's start, for the telemetry
CLOCK_BINS = ((0, 1995, "<=1995"), (1996, 2010, "2010"), (2011, 2025, "2025"), (2026, 99999, ">=2040"))
XID_INFO = re.compile(r"NVRM: Xid \(PCI:[^)]*\): (\d+), pid=(\d+),.*?Info (0x[0-9a-f]+)")


# -------------------------------------------------------------- binomial ----

def binom_cdf(k: int, n: int, p: float) -> float:
    """P(X <= k) for X ~ Binomial(n, p)."""
    if k < 0:
        return 0.0
    if k >= n or p <= 0.0:
        return 1.0
    if p >= 1.0:
        return 0.0
    lp, lq = math.log(p), math.log1p(-p)
    base = math.lgamma(n + 1)
    s = 0.0
    for i in range(k + 1):
        s += math.exp(base - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * lp + (n - i) * lq)
    return min(1.0, s)


def _bisect(f, lo: float = 0.0, hi: float = 1.0, it: int = 100) -> float:
    """The root of f, which is increasing on [lo, hi]."""
    for _ in range(it):
        mid = (lo + hi) / 2
        if f(mid) < 0:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """The exact two-sided 1 - alpha interval for k successes in n."""
    if n <= 0:
        return 0.0, 1.0
    lo = 0.0 if k == 0 else _bisect(lambda p: (1 - binom_cdf(k - 1, n, p)) - alpha / 2)
    hi = 1.0 if k == n else _bisect(lambda p: alpha / 2 - binom_cdf(k, n, p))
    return lo, hi


def cell(k: int, n: int) -> str:
    if n == 0:
        return "-"
    lo, hi = clopper_pearson(k, n)
    return f"{k}/{n} = {k / n:.3f} [{lo:.3f}, {hi:.3f}]"


# ------------------------------------------------------------------ data ----

def read_jsonl(p: Path) -> list[dict]:
    if not p.exists():
        return []
    out = []
    for ln in p.read_text().splitlines():
        ln = ln.strip()
        if ln:
            try:
                out.append(json.loads(ln))
            except ValueError:
                pass   # a line cut by a stop
    return out


def condition_key(c: dict) -> str:
    parts = [f"arm={c.get('arm')}", f"ub={c.get('ub') or 'default'}"]
    for k, label in (("precede_decode", "decode-before"), ("launch_blocking", "CUDA_LAUNCH_BLOCKING"),
                     ("disable_graphs", "no-graphs")):
        if c.get(k):
            parts.append(label)
    th = c.get("thermal") or "none"
    if th == "cold":
        parts.append(f"cold idle {c.get('idle_s'):g}s")
    elif th == "warm":
        parts.append(f"warm >= {c.get('warm_temp')}C")
    if c.get("locked_clocks"):
        parts.append(f"lgc {c['locked_clocks']}")
    parts.append("offsets=zero" if c.get("offsets_zeroed") else "offsets=booted")
    return " ".join(parts)


def offsets_cell(env: dict) -> str:
    """The Runs table's offsets: as booted, or zeroed with the maximum clocks
    the driver recorded then."""
    if not env:
        return "?"
    if not (env.get("conditions") or {}).get("offsets_zeroed"):
        return "+100/+800 (as booted)"
    zm = (env.get("args") or {}).get("offsets_zeroed") or "?"
    return f"0/0 (max clocks {zm.replace(',', '/')})"


def load_run(d: Path) -> dict:
    env = json.loads((d / "replay_env.json").read_text()) if (d / "replay_env.json").exists() else {}
    end = None
    for name in ("REPLAY_COMPLETE.json", "REPLAY_STOPPED.json"):
        if (d / name).exists():
            end = {"file": name, **json.loads((d / name).read_text())}
    rows = read_jsonl(d / "requests.jsonl")
    for r in rows:
        r["_run"] = d.name
        r["_cond"] = condition_key(r.get("conditions") or {})
    cal = json.loads((d / "calibration.json").read_text()) if (d / "calibration.json").exists() else None
    return {"dir": d, "env": env, "end": end, "rows": rows, "instances": read_jsonl(d / "instances.jsonl"),
            "calibration": cal, "telemetry": read_telemetry(d / "telemetry.csv"),
            "driver_complete": (d / "RUN_COMPLETE").exists()}


def _tool():
    """bench/prefill_replay.py, for the server's cut points: one definition for both."""
    spec = importlib.util.spec_from_file_location("prefill_replay_rep", ROOT / "bench" / "prefill_replay.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


T = _tool()


def shape(rows: list[dict]) -> collections.Counter:
    """Each row's prompt tokens `_n`, its prompt's main chunk at the default -ub
    `_main`, its largest batch at its own -ub `_seg`, and for a failure the
    batch it failed in `_fail`; the counter of where `_n` came from."""
    src = collections.Counter()
    for r in rows:
        ub = (r.get("conditions") or {}).get("ub")
        for key, label in (("n_prompt_logged", "server log"), ("n_prompt_server", "server's answer"),
                           ("n_prompt_calibrated", "fitting")):
            if r.get(key):
                r["_n"] = r[key]
                src[label] += 1
                break
        else:
            r["_n"] = None
            src["none"] += 1
        n = r["_n"]
        r["_main"] = T.largest_segment(n, None) if n else None
        r["_seg"] = T.largest_segment(n, ub) if n else None
        r["_fail"] = None
        starts = r.get("chunk_starts") or []
        if n and r.get("outcome") in FAILURES + ("conn_error",) and starts:
            r["_fail"] = next((x for x in T.server_segments(n, ub) if x[0] == starts[-1]), [starts[-1], None])
        r["_cuts_ok"] = (starts == [x[0] for x in T.server_segments(n, ub)]) if n and \
            r.get("prefill_logged_complete") else None
    return src


def batches(n: int, ub) -> str:
    return "/".join(str(e - b) for b, e in T.server_segments(n, ub))


def bucket(main: int | None) -> int | None:
    return None if main is None else int(math.floor((main + 5) / 10) * 10)


# ------------------------------------------------------------- telemetry ----

def _num(s: str) -> float | None:
    m = re.match(r"\s*(-?[0-9.]+)", s or "")
    return float(m.group(1)) if m else None


def read_telemetry(p: Path) -> dict | None:
    """{"t": [unix], "power": [...], "util": [...], "gfx": [...], "temp": [...]} from nvidia-smi's csv."""
    if not p.exists():
        return None
    lines = p.read_text(errors="replace").splitlines()
    if not lines:
        return None
    head = [h.strip() for h in lines[0].split(",")]

    def col(prefix):
        return next((i for i, h in enumerate(head) if h.startswith(prefix)), None)
    ix = {"power": col("power.draw"), "util": col("utilization.gpu"), "gfx": col("clocks.current.graphics"),
          "temp": col("temperature.gpu")}
    out = {"t": [], **{k: [] for k in ix}}
    for ln in lines[1:]:
        f = [x.strip() for x in ln.split(",")]
        try:
            ts = time.mktime(time.strptime(f[0][:19], "%Y/%m/%d %H:%M:%S")) + float("0" + f[0][19:])
        except (ValueError, IndexError):
            continue
        out["t"].append(ts)
        for k, i in ix.items():
            out[k].append(_num(f[i]) if i is not None and i < len(f) else None)
    return out if out["t"] else None


def sample_at(tel: dict, t: float, key: str):
    """The last sample at or before t, if it is within 1.5 s of it."""
    i = bisect.bisect_right(tel["t"], t) - 1
    if i < 0 or t - tel["t"][i] > 1.5:
        return None
    return tel[key][i]


def max_clock(tel: dict | None) -> str:
    vals = [v for v in (tel or {}).get("gfx", []) if v is not None]
    return f"{max(vals):.0f}" if vals else "no telemetry"


def clock_bin(c: float | None) -> str | None:
    if c is None:
        return None
    return next(label for lo, hi, label in CLOCK_BINS if lo <= c <= hi)


# ---------------------------------------------------------------- report ----

def report(dirs: list[Path]) -> str:
    runs = [load_run(d) for d in dirs]
    rows = [r for run in runs for r in run["rows"]]
    src = shape(rows)
    scored = [r for r in rows if r.get("scored")]
    conds = sorted({r["_cond"] for r in scored})
    o = ["# Prefill-only replay: crashes by prompt length and condition", "",
         "Diagnostic, not a registered phase (docs/xid_replay.md). A failure is a scored prefill-only "
         "request whose server died or logged a CUDA error (crash), or did not answer and was stopped "
         "(hang). Intervals: exact 95 % (Clopper-Pearson).", ""]

    o += ["## Runs", "", "The highest graphics clock is the telemetry's, over the whole run: under a locked "
          "clock (lgc) it shows whether the lock held. Offsets: graphics / memory transfer rate, MHz; a "
          "zeroed run shows the maximum clocks nvidia-smi reported once they were 0.", "",
          "| run | condition | offsets | scored | failures | servers | ended | complete | "
          "highest graphics clock MHz |",
          "|---|---|---|---|---|---|---|---|---|"]
    for run in runs:
        rs = [r for r in run["rows"] if r.get("scored")]
        c = condition_key(run["env"].get("conditions") or {}) if run["env"] else "?"
        e = run["end"] or {}
        o.append(f"| {run['dir'].name} | {c} | {offsets_cell(run['env'])} | {len(rs)} | {sum(r.get('outcome') in FAILURES for r in rs)} | "
                 f"{len(run['instances'])} | {e.get('reason', 'no end record')} | "
                 f"{'yes' if run['driver_complete'] and e.get('file') == 'REPLAY_COMPLETE.json' else 'NO'} | "
                 f"{max_clock(run['telemetry'])} |")
    o.append("")

    notes = []
    for run in runs:
        cal = run["calibration"]
        if cal:
            off = [k for k, v in cal.get("synthetic", {}).items() if not v.get("exact")]
            if off:
                notes.append(f"{run['dir'].name}: {len(off)} synthetic prompts could not be fitted exactly: "
                             + ", ".join(off))
            bad = [f"{k} {v['n_prompt_calibrated']} (Phase E {v['n_prompt_phase_e']})"
                   for k, v in cal.get("mt", {}).items() if v["n_prompt_calibrated"] != v["n_prompt_phase_e"]]
            if bad:
                notes.append(f"{run['dir'].name}: MT-Bench prompts tokenized unlike Phase E: " + ", ".join(bad))
    mism = [r for r in rows if r.get("n_prompt_server") is not None
            and r["n_prompt_server"] != r.get("n_prompt_calibrated")]
    if mism:
        notes.append(f"{len(mism)} answered requests whose prompt tokens differ from the fitting's, e.g. "
                     f"{mism[0]['prompt_id']}: {mism[0]['n_prompt_server']} vs {mism[0]['n_prompt_calibrated']}")
    cut_bad = [r for r in rows if r.get("_cuts_ok") is False]
    if cut_bad:
        r = cut_bad[0]
        notes.append(f"{len(cut_bad)} completed requests whose logged batch starts are not the cuts this report "
                     f"computes, e.g. {r['prompt_id']}: logged {r.get('chunk_starts')}, computed "
                     f"{[x[0] for x in T.server_segments(r['_n'], (r.get('conditions') or {}).get('ub'))]}; "
                     f"the batch tables below are wrong by that much")
    other = collections.Counter(r.get("outcome") for r in scored if r.get("outcome") not in FAILURES + ("ok",))
    if other:
        notes.append("scored requests neither answered nor failed (left out of the rates): "
                     + ", ".join(f"{k} {v}" for k, v in sorted(other.items(), key=str)))
    if notes:
        o += ["Notes:", ""] + [f"- {n}" for n in notes] + [""]
    o += ["Prompt tokens of a row, by source: " + ", ".join(f"{k} {v}" for k, v in src.most_common()) + ". "
          "The batches are computed from them and the condition's -ub, as the server cuts them: at the "
          f"user message's start ({T.USER_START}), and 4 + ub and 4 tokens before the end.", ""]

    def counted(rs):
        rs = [r for r in rs if r.get("outcome") in FAILURES + ("ok",)]
        return sum(r["outcome"] in FAILURES for r in rs), len(rs)

    def table(title, key, label):
        out = [title, "", f"| {label} | " + " | ".join(conds) + " |", "|---|" + "---|" * len(conds)]
        for b in sorted({bucket(r[key]) for r in scored if r.get(key) is not None}):
            out.append(f"| {b} | " + " | ".join(
                cell(*counted([r for r in scored if r["_cond"] == c and bucket(r.get(key)) == b])) for c in conds)
                + " |")
        return out + [""]

    o += table("## By the prompt's main chunk at the default -ub (prompt tokens - 28; 10-token buckets)",
               "_main", "main chunk at -ub 512")
    o += ["The same prompts in every column: a prompt's row does not move with -ub.", ""]
    o += table("## By the largest batch the server cuts the prompt into at the condition's -ub", "_seg",
               "largest batch")
    o += [f"## Inside and outside the main chunks of the six crashing prompts ({DANGER[0]}-{DANGER[1]} "
          "at the default -ub)", "", "| condition | inside | outside |", "|---|---|---|"]
    for c in conds:
        rs = [r for r in scored if r["_cond"] == c and r.get("_main") is not None]
        ins = [r for r in rs if DANGER[0] <= r["_main"] <= DANGER[1]]
        out = [r for r in rs if not DANGER[0] <= r["_main"] <= DANGER[1]]
        o.append(f"| {c} | {cell(*counted(ins))} | {cell(*counted(out))} |")
    o.append("")

    mt = sorted({r["prompt_id"] for r in scored if r.get("prompt_set") == "mt"})
    if mt:
        o += ["## The MT-Bench prompts", "", "| prompt | tokens | batches (-ub: sizes) | " + " | ".join(conds)
              + " |", "|---|---|---|" + "---|" * len(conds)]
        for p in mt:
            rs = [r for r in scored if r["prompt_id"] == p and r.get("_n")]
            ns = sorted({r["_n"] for r in rs})
            ubs = sorted({(r.get("conditions") or {}).get("ub") or T.DEFAULT_UB for r in rs})
            segs = "; ".join(f"{u}: {batches(ns[0], u)}" for u in ubs) if ns else "-"
            cells = [cell(*counted([r for r in scored if r["_cond"] == c and r["prompt_id"] == p])) for c in conds]
            o.append(f"| {p} | {', '.join(map(str, ns))} | {segs} | " + " | ".join(cells) + " |")
        o.append("")

    fails = [r for r in rows if r.get("outcome") in FAILURES + ("conn_error",)]
    o += ["## Every failure", "",
          "| run | seq | kind | condition | prompt | tokens | batch it failed in | outcome | s since ready | "
          "s to death | Xid (code, Info) | first error line |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in fails:
        xs = [XID_INFO.search(x) for x in r.get("xid_lines") or []]
        xid = ", ".join(f"{m.group(1)} {m.group(3)}" for m in xs if m) or "none for its pid"
        death = (f"{r['t_death_unix'] - r['t_start_unix']:.1f}" if r.get("t_death_unix") else "-")
        err = (r.get("error_lines") or [""])[0].replace("|", "/")[:90]
        f = r.get("_fail")
        seg = f"[{f[0]}, {f[1]}) = {f[1] - f[0]}" if f and f[1] is not None else (f"from {f[0]}" if f else "-")
        o.append(f"| {r['_run']} | {r['seq']} | {r['kind']} | {r['_cond']} | {r['prompt_id']} | "
                 f"{r.get('_n')} | {seg} | {r['outcome']} | {r.get('since_ready_s')} | "
                 f"{death} | {xid} | {err} |")
    o.append("")
    nx = sum(1 for r in fails if r.get("outcome") == "crash" and r.get("xid_lines"))
    nc = sum(1 for r in fails if r.get("outcome") == "crash")
    o += [f"{nx} of {nc} crashes have an Xid line naming their server's pid.", ""]
    idle = [(run["dir"].name, i) for run in runs for i in run["instances"]
            if "between requests" in (i.get("end_reason") or "")]
    o += ["## Servers that died between requests", ""]
    o += ([f"- {name}: instance {i['instance']} (pid {i.get('pid')}): {i['end_reason']}" for name, i in idle]
          or ["None."]) + [""]
    inst = [i for run in runs for i in run["instances"] if i.get("ready_s") is not None]
    if inst:
        rd = sorted(i["ready_s"] for i in inst)
        o += [f"Servers started: {len(inst)}; seconds to healthy: median {statistics.median(rd):.1f}, "
              f"max {rd[-1]:.1f}.", ""]
    o += telemetry_section(runs)
    return "\n".join(o) + "\n"


def telemetry_section(runs: list[dict]) -> list[str]:
    o = ["## Telemetry around failures (1 s samples)", ""]
    with_tel = [run for run in runs if run["telemetry"]]
    if not with_tel:
        return o + ["No telemetry.csv in these runs.", ""]
    per_k = collections.defaultdict(lambda: {"power": [], "util": [], "gfx": []})
    sig = []
    pre = []   # (condition, failed, gfx before) for scored rows in the danger zone
    for run in with_tel:
        tel = run["telemetry"]
        for r in run["rows"]:
            if r.get("outcome") in FAILURES:
                for k in K_RANGE:
                    t = r["t_start_unix"] + k
                    for key in ("power", "util", "gfx"):
                        v = sample_at(tel, t, key)
                        if v is not None:
                            per_k[k][key].append(v)
                end = r.get("t_death_unix") or r["t_end_unix"]
                ks = [k for k in range(1, int(end - r["t_start_unix"]))]
                hung = [k for k in ks if (sample_at(tel, r["t_start_unix"] + k, "util") or 0) >= 99
                        and (sample_at(tel, r["t_start_unix"] + k, "power") or 999) < 200]
                sig.append((r["_run"], r["seq"], len(hung), len(ks)))
            if r.get("scored") and r.get("outcome") in FAILURES + ("ok",) and r.get("_main") is not None \
                    and DANGER[0] <= r["_main"] <= DANGER[1]:
                pre.append((r["_cond"], r["outcome"] in FAILURES,
                            sample_at(tel, r["t_start_unix"] - 0.01, "gfx")))
    if per_k:
        o += ["Seconds from the failed request's start: median power, median graphics clock, and the share "
              "of samples at 99 % utilisation or more.", "",
              "| s | n | power W | clock MHz | util >= 99 % |", "|---|---|---|---|---|"]
        for k in K_RANGE:
            d = per_k[k]
            if d["power"]:
                share = sum(u >= 99 for u in d["util"]) / len(d["util"]) if d["util"] else float("nan")
                gfx = f"{statistics.median(d['gfx']):.0f}" if d["gfx"] else "-"
                o.append(f"| {k} | {len(d['power'])} | {statistics.median(d['power']):.0f} | {gfx} | "
                         f"{share:.2f} |")
        o.append("")
        o += ["The hang's signature, per failure: seconds from start + 1 to death - 1 at 99 % utilisation "
              "or more and under 200 W, of the seconds in that span: "
              + ", ".join(f"{run} seq {s}: {h}/{n}" for run, s, h, n in sig) + ".", ""]
    if pre:
        conds = sorted({c for c, _, _ in pre})
        o += [f"Main chunks {DANGER[0]}-{DANGER[1]}: failures by the graphics clock of the last sample before "
              "the request (the hypothesis of the research notes: a higher boost bin, more crashes), per "
              "condition. A condition changes both the clock and the rate, so the columns are never pooled.", "",
              "| clock before | " + " | ".join(conds) + " |", "|---|" + "---|" * len(conds)]
        for _, _, label in CLOCK_BINS:
            cells = []
            for c in conds:
                sel = [f for cc, f, g in pre if cc == c and clock_bin(g) == label]
                cells.append(cell(sum(sel), len(sel)))
            o.append(f"| {label} | " + " | ".join(cells) + " |")
        none = sum(1 for _, _, g in pre if g is None)
        o += ["", f"{none} of {len(pre)} requests had no sample within 1.5 s before them.", ""]
    return o


def main(argv: list[str]) -> int:
    if not argv:
        print(__doc__, file=sys.stderr)
        return 2
    dirs = [Path(a) for a in argv]
    missing = [str(d) for d in dirs if not (d / "requests.jsonl").exists()]
    if missing:
        print(f"no requests.jsonl in {', '.join(missing)}", file=sys.stderr)
        return 2
    sys.stdout.write(report(dirs))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
