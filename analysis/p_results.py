"""Phase P's results as the documents state them.

Prints PREREGISTRATION.md's "### Phase P results" subsection and Phase P's
parts of the documents (its page, its row in the table of phases and its item in
"What it found"), from three sources: the run's committed report
(analysis/p_report_<run>.md, which analysis/p_report.py reproduces byte for
byte from the run's directory), the run's own files (its records, env.txt,
kernel log and retry lists, the two load pilots and the chain logs, read here
and through analysis/p_report.py's loader) and Phase P's registration. Every
figure comes from them, and so does every direction and verdict word: where a
sentence's shape assumes a direction or a verdict, the script checks the
figures against it and stops when they do not fit, rather than print a
sentence the data do not support.

Phase P takes no decision: its registration has the README report each verdict
as a statement about the new file at depth 2 on this build, and nothing here
says more. What the report describes and does not judge is labelled so, and so
is what this script computes beyond the report (the loops past the registered
unit, the families without their blocks, T1 without he123_code, the square's
time and the crash rate the run bounds).

tests/test_p_results.py holds each committed text to this output byte for byte.

    python3 analysis/p_results.py results/p1_20261218_092059
"""
from __future__ import annotations

import contextlib
import datetime
import functools
import io
import json
import math
import re
import statistics as st
import sys
import textwrap
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "bench"))
import disclosures as DS  # noqa: E402
import n_predictions as NP  # noqa: E402
import p_predictions as PP  # noqa: E402
import p_report as PR  # noqa: E402
import layout as LY  # noqa: E402

DATE = "2026-12-18"
RESULTS = "### Phase P results, "
README_HEADING = "# P: thinking off, and requests in flight, on Phase N's build"
ANCHOR = "#p-thinking-off-and-requests-in-flight-on-phase-ns-build"
FIRST_PILOT = "results/pilot/pload_20261218_040141"     # refused by the control's argv reading (PR #70)
PILOT = "results/pilot/pload_20261218_080049"           # the pilot the run names
CHAIN = "results/chain_p_20261217"
N_RUN = "results/n1_20261216_103002"
UNIT = re.compile(r"(\d) (W|MHz|ms|s|h|%|MiB|GB|tokens\b)")
LOOP_MAX = 64              # the wider search for loops: units of UNIT_MAX + 1 to this many characters
HE = "he123_code"
DEVIATIONS = "#### Deviations from Phase P's registration"
DEVIATIONS_ANCHOR = "PREREGISTRATION.md#deviations-from-phase-ps-registration"
B1, M1 = PP.BASE, PP.MTP
B0, M0 = PP.arm(False, think=False), PP.arm(True, think=False)
B2, M2, B4, M4 = PP.arm(False, 2), PP.arm(True, 2), PP.arm(False, 4), PP.arm(True, 4)
Z95 = 0.05                 # a 95 % one-sided bound with no event in n trials: 1 - 0.05 ** (1 / n)
CF_UNIT = 20               # the counterfactual: the repeat rule read to this many characters, past the registered 16
# commits the deviations name, each checked against the history by tests/test_p_results.py where there is one
REGISTERED = "76f2cab"     # Phase P's registration's first commit, since which the rule's sentence in Rules is unchanged
REG_MERGE = ("2026-12-17T12:32:12Z", "5a74060")   # PR #67, which merged it: GitHub's merged_at and the merge commit
HARNESS = "e574dfa"        # analysis/p_report.py written, before any data: its left-out rule and its 1-in-flight listing
AFTER = "0c3e19e"          # the results commit: the fixes, the described items, the rule change and the loop search
# the pull requests merged after the run that changed bench/retest_runner.py, as of RUNNER_AS_OF, so that the report's
# note under its title says the runner that ran is not the tree's (tests/test_p_results.py reads them from the history,
# up to that commit, in a full clone)
RUNNER_CHANGED_AFTER = (("#73", "which changed how the runner starts and stops servers"),)
RUNNER_AS_OF = ("2026-12-23", "f17b94e")   # the date the sentence is read at, and main then (PR #73's merge)
PILOT_ROW = "c95b9c7"      # Phase G's pilot row, which keeps prompt_ms, inherited by Phase P's pilot


def need(ok: bool, why: str) -> None:
    """The words printed assume this; when the figures do not fit them, stop."""
    if not ok:
        raise SystemExit(f"p_results: the text does not fit the data: {why}")


def para(*sentences: str, initial: str = "", indent: str = "") -> str:
    """Sentences joined and wrapped at 78 columns; no line may start what Markdown reads as a list,
    heading, table row or quote."""
    text = UNIT.sub("\\1\x00\\2", " ".join(sentences))
    text = textwrap.fill(text, 78, initial_indent=initial, subsequent_indent=indent,
                         break_long_words=False, break_on_hyphens=False).replace("\x00", " ")
    for line in text.split("\n")[1:]:
        s = line[len(indent):]
        need(not re.match(r"(- |\* |\+ |\d+[.)] |#{1,6} |\||>)", s), f"a wrapped line reads as Markdown: {s[:30]!r}")
    return text


def listed(xs) -> str:
    xs = list(xs)
    return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]


def n(x: int) -> str:
    return f"{x:,}"


def bound(k: int) -> float:
    """The per-request rate that k requests without a crash rule out at 95 %: 1 - 0.05 ** (1 / k)."""
    return 1 - Z95 ** (1 / k)


# ---- the report -----------------------------------------------------------------------
def facts(rep: str) -> dict:
    """The figures the documents quote, as the report prints them."""
    f: dict = {}

    def one(pat: str, text: str = rep):
        m = re.search(pat, text, re.M)
        need(m is not None, f"the report has no line matching {pat[:70]!r}")
        return m

    def part(a: str, b: str) -> str:
        need(a in rep and b in rep, f"the report has no part from {a!r} to {b!r}")
        return rep[rep.index(a):rep.index(b)]

    f["run"] = one(r"^# Phase P, (\S+): (\d+) of (\d+) requests counted$").groups()
    f["gated"] = "\nNo verdicts" in rep
    f["degrade"] = [int(x) for x in re.findall(r" (\d+)(?:,|$)", one(r"^- arm-runs not counted for a `Drafts may "
                                                                       r"degrade` line .*?: (.*)$").group(1))]
    f["missing"] = int(one(r"^- arm-runs with none counted after both retry rounds: (\d+)").group(1))
    f["left_out"] = re.findall(r"'([^']+)'", one(r"^- prompts left out of family T .*?: (.*)$").group(1))
    f["left_why"] = dict(re.findall(r"^  - (\S+): (.*)$", part("\n## Requests\n", "\n## Crashes"), re.M))
    f["crashes"] = re.findall(r"^- (\S+): P (\d+), D (\d+), O (\d+)$", rep, re.M)
    f["rule"] = re.findall(r"^- (\S+) against (\S+): (\d+) own crashes against the baseline's (\d+); .*?: "
                           r"(FAILING|not failing); of its own, (\d+) with the kernel log unreadable$", rep, re.M)
    f["xid"] = one(r"^Every Xid line in kernel\.log: (.*)$").group(1)
    f["hits"] = re.findall(r"^- (sq1|retry|retry2) (\S+) rep(\d+) (\S+): (repeat|acceptance)(?:, unit .*?)?: (.*)$",
                           part("\n## Collapses", "\n## The known negative"), re.M)
    f["kn"] = one(r"^- (holds|fails|not judged): (\d+) of (\d+) judged pairs of arm and prompt differ").groups()
    rows = re.findall(r"^\| ([TF]\d): (.*?) \| (\d+|-) \| (\d+) \| ([0-9.]+) \| ([0-9.]+) to ([0-9.]+) "
                      r"\(([0-9.]+) %\) \| [0-9.]+ \| (.*?) \|$", rep, re.M)
    f["rows"] = {q: {"label": lab, "prompts": p, "blocks": int(b), "m": m, "lo": lo, "hi": hi, "level": lv, "v": v}
                 for q, lab, p, b, m, lo, hi, lv, v in rows}
    f["decision"] = part("\n## Decision", "\n## Predictions")
    f["preds"] = dict(re.findall(r"^- (\d), [^:]*: (.*)$", part("\n## Predictions", "\n## Described"), re.M))
    f["arm"] = {a: {"requests": int(c), "tokens": int(t), "cap": int(k), "first": ft} for a, c, t, k, ft in
                re.findall(r"^- (\S+): (\d+) counted requests; tokens median (\d+), (\d+) reached 2,048; with "
                           r"reasoning text \d+; median ms to the first streamed token ([0-9.]+)$", rep, re.M)}
    f["accepted"] = dict(re.findall(r"^- (\S+): .*\n  - drafted tokens accepted: \d+ of \d+ \(([0-9.]+)\)$", rep, re.M))
    slow = part("\n### Requests whose first streamed token", "\n### Each arm-run:")
    f["slow"] = {int(k): (med, int(c)) for k, med, c in
                 re.findall(r"^- at (\d) in flight: median ([0-9.]+) ms; (\d+) later than", slow, re.M)}
    f["slow_list"] = re.findall(r"^  - (\S+) rep(\d+) (\S+)$", slow, re.M)
    f["own"] = {a: (md, pp, po) for a, md, pp, po in re.findall(
        r"^- (\S+): median ([0-9.]+) tok/s over \d+ requests; per prompt ([0-9.]+) tok/s over \d+ prompts; pooled "
        r"([0-9.]+) tok/s$", rep, re.M)}
    off = part("\n### Thinking off against thinking on", "\n### The text at two")
    f["off"] = one(r"^- \S+ over \S+, per prompt: ([0-9.]+) \(([0-9.]+) to ([0-9.]+), 98\.33 %\), \d+ prompts$",
                   off).groups()
    f["off_k"] = one(r"^- \S+ over \S+, over the first k tokens .*?, per prompt: ([0-9.]+) \(([0-9.]+) to "
                     r"([0-9.]+), 98\.33 %\), \d+ prompts$", off).groups()
    f["off_arm"] = {a: (t, w, fa, int(k), int(x)) for a, t, w, fa, k, x in re.findall(
        r"^- (\S+): response tokens median (\d+), whole ms median ([0-9.]+), ms to the first answer chunk median "
        r"([0-9.]+) over (\d+) requests \((\d+) with none\)$", off, re.M)}
    f["same"] = {a: int(k) for a, k in re.findall(r"^- (\S+): the same text in every block and as \S+'s in (\d+) of "
                                                  r"100 prompts$", rep, re.M)}
    f["queue"] = one(r"^- in the prompt file's order: (\d+) of (\d+) counted arm-runs$").groups()
    f["by_pos"] = {a: (x, y) for a, x, y in re.findall(r"^- (\S+): ([0-9.]+), ([0-9.]+) over \d+ requests, 0 not "
                                                       r"read$", rep, re.M)}
    f["step"] = {a: (t, c) for a, t, c in re.findall(r"^- (\S+): ([0-9.]+) tokens a verification step, a step "
                                                     r"costing ([0-9.]+) times", rep, re.M)}
    f["clean"] = {q: (m, lo, hi, int(k), held) for q, m, lo, hi, k, held in re.findall(
        r"^- (F\d): .*?: ([0-9.]+) \(([0-9.]+) to ([0-9.]+)\) over (\d+) blocks; blocks left out (.*)$", rep, re.M)}
    f["grades"] = {a: tuple(int(x) for x in g) for a, *g in re.findall(
        r"^- (\S+): GSM8K strict (\d+) and lenient (\d+) of (\d+); HumanEval passed (\d+) of (\d+)$", rep, re.M)}
    f["power"] = {a: (int(k), int(t), sm, w) for a, sm, w, k, t in re.findall(r"^- (\S+): SM (\d+) MHz, (\d+) W, power cap in (\d+) "
                                                                 r"of (\d+) samples", rep, re.M)}
    return f


# ---- the run's own files ----------------------------------------------------------------
def registered() -> dict:
    """The registration's figures the texts quote: the time estimate, the pilot's crash bound and the length
    the estimate's low end took for a thinking-off response."""
    text = (ROOT / "PREREGISTRATION.md").read_text(encoding="utf-8")
    sec = " ".join(text[text.index("\n" + PP.HEADING + "\n"):].split())
    sec = sec[:sec.index(RESULTS)] if RESULTS in sec else sec

    def one(pat: str):
        m = re.findall(pat, sec)
        need(len(m) == 1, f"the registration states {pat[:50]!r} {len(m)} times, not once")
        return m[0]
    r = {}
    # the estimate's arm-runs, its low column (analysis/p_predictions_output.md, which the registration's Cost cites)
    out = (ROOT / "analysis" / "p_predictions_output.md").read_text(encoding="utf-8")
    est = dict(re.findall(r"^\| ([124] (?:on |off )?(?:none|MTP)) \| ([0-9.]+) \| [0-9.]+ \|$", out, re.M))
    labels = {B1: "1 on none", M1: "1 on MTP", B0: "1 off none", M0: "1 off MTP", B2: "2 none", M2: "2 MTP",
              B4: "4 none", M4: "4 MTP"}
    need(set(est) == set(labels.values()), "the estimate's table is not one row an arm")
    r["arm_est"] = {a: est[k] for a, k in labels.items()}
    r["rest_est"] = re.findall(r"^\| stop, start and warm-up, 8 arm-runs \| ([0-9.]+) \| [0-9.]+ \|$", out, re.M)
    need(len(r["rest_est"]) == 1, "the estimate's table has no one row for the stops and starts")
    r["rest_est"] = r["rest_est"][0]
    r["block_lo"], r["block_hi"], r["run_lo"], r["run_hi"] = one(
        r"A block takes ([0-9.]+) to ([0-9.]+) min and the run ([0-9.]+) to ([0-9.]+) h")
    k, b = one(r"(\d+) requests without a crash rule out, at 95 %, only a per-request crash rate above ([0-9.]+)")
    r["pilot_k"], r["pilot_bound"] = int(k), b
    r["answers"] = int(one(r"bounded by Phase N's answers \((\d+) tokens on average"))
    need(f"{bound(r['pilot_k']):.3f}" == r["pilot_bound"], "the registration's pilot bound is not 1 - 0.05 ** (1 / k)")
    return r


def loops(rec_rows: dict) -> list[tuple]:
    """(arm, block, tag, unit length) of every response whose last 512 tokens hold a unit of UNIT_MAX + 1 to
    LOOP_MAX characters repeating without a break over RUN_CHARS or more, and no unit the registered rule reads
    (p_predictions `tail`, `repeat_unit`): that rule's search with longer units, which the registration does not
    count. A unit of the rule's repeated is a longer unit too, and its response is the rule's, not one more."""
    out = []
    for (arm, b, tag), x in sorted(rec_rows.items(), key=lambda kv: (PR.ARMS.index(kv[0][0]), kv[0][1], kv[0][2])):
        text = PP.tail((x.get("reasoning_content") or "") + (x.get("content") or ""), x["predicted_n"])
        if PP.repeat_unit(text) is not None:
            continue
        for u in range(PP.UNIT_MAX + 1, LOOP_MAX + 1):
            if re.search(r"(.{%d})\1{%d,}" % (u, math.ceil(PP.RUN_CHARS / u) - 1), text, re.S):
                out.append((arm, b, tag, u))
                break
    return out


def run_facts(run: Path) -> dict:
    """What the run's own files give, and what this script computes from them beyond the report."""
    r: dict = {}
    env = (run / "env.txt").read_text(encoding="utf-8")
    r["env_date"] = re.search(r"^date: (\S+)$", env, re.M).group(1)
    r["commit"] = re.search(r"^git: ([0-9a-f]{40}) 0 modified tracked files$", env, re.M).group(1)
    r["done"] = (run / "RUN_COMPLETE").read_text(encoding="utf-8").strip()
    r["retries"] = [(run / f"retries_{k}.txt").read_text(encoding="utf-8") for k in (1, 2)]
    r["control"] = (run / "p_control_check.txt").read_text(encoding="utf-8").split()
    r["kernel"] = (run / "kernel.log").read_text(encoding="utf-8")
    recs, rows = {}, {}
    for f in sorted((run / "sq1").glob("*__rep*.json")):
        rec = json.loads(f.read_text(encoding="utf-8"))
        recs[(rec["arm"], rec["repeat"])] = rec
        for x in rec["rows"]:
            rows[(rec["arm"], rec["repeat"], x["tag"])] = x
    r["records"], r["rows"] = len(recs), len(rows)
    # the square: from its first server's start to its last answer, on the wall clock (each instance's offset)
    starts = [s["t_start_unix"] for rec in recs.values() for s in rec["servers"]]
    ends = [max(x["t_end"] for x in rec["rows"]) + rec["servers"][-1]["wall_offset_end"] for rec in recs.values()]
    r["hours"] = (max(ends) - min(starts)) / 3600
    # 420 W around every arm-run: nvidia-smi's power.limit, read before and after it (the runner's GPU_FIELDS, which
    # the manifest records; not the enforced limit)
    fields = json.loads((run / "sq1" / "manifest.json").read_text(encoding="utf-8"))["gpu_fields"].split(",")
    i = fields.index("power.limit")
    lim = [[x.strip() for x in rec[k].split(",")][i] for rec in recs.values() for k in ("gpu_before", "gpu_after")]
    r["limits"] = sorted(set(lim))
    r["limit_reads"] = len(lim)
    # the enforced limit: read by the chain alone, at its start and its end
    log = (ROOT / CHAIN / "chain_p1_20261218_092029" / "chain.log").read_text(encoding="utf-8")
    r["enforced"] = re.findall(r"\] card as booted, enforced (\d+) W \((\w+)\)$", log, re.M)
    # each arm's arm-run, its first request's start to its last answer, in minutes, the mean over its blocks
    per: dict = {}
    for rec in recs.values():
        per.setdefault(rec["arm"], []).append(
            (max(x["t_end"] for x in rec["rows"]) - min(x["t_start"] for x in rec["rows"])) / 60)
    r["arm_min"] = {a: st.mean(v) for a, v in per.items()}
    r["telemetry_cols"] = (run / "telemetry.csv").read_text(encoding="utf-8").split("\n", 1)[0]
    # the MTP arms' requests, all and at two and four in flight
    r["mtp_n"] = sum(1 for k in rows if PR.is_mtp(k[0]))
    r["mtp_n_flight"] = sum(1 for k in rows if PR.is_mtp(k[0]) and PR.level(k[0]) > 1)
    r["think0_mean"] = {a: st.mean(x["predicted_n"] for k, x in rows.items() if k[0] == a) for a in (B0, M0)}
    # he123_code with thinking off at depth 2, every block
    he = [rows[(M0, b, HE)] for b in range(PR.REPEATS)]
    r["he"] = {"drafted": {(x.get("timings") or {}).get("draft_n") for x in he},
               "accepted": {(x.get("timings") or {}).get("draft_n_accepted") for x in he},
               "tokens": {x["predicted_n"] for x in he}, "ends": {x.get("finish_reason") for x in he},
               "texts": len({NP.text(x) for x in he})}
    # the counted collapse's response
    r["rows_of"] = rows
    r["loops"] = loops(rows)
    # the prompt lengths, the longest first
    r["prompt_n"] = sorted({k[2]: x["prompt_n"] for k, x in rows.items() if k[0] == B1}.items(),
                           key=lambda kv: (-kv[1], kv[0]))
    r["prompt_n_off"] = sorted({k[2]: x["prompt_n"] for k, x in rows.items() if k[0] == B0}.items(),
                               key=lambda kv: (-kv[1], kv[0]))
    r["counted"] = sorted({sum(k[0] == a for k in rows) for a in (B1, M1, B0, M0)})
    # at two and four in flight, prompts whose text is the same in every block
    tags = sorted({k[2] for k in rows})
    r["same_blocks"] = {a: sum(len({NP.text(rows[(a, b, t)]) for b in range(PR.REPEATS)}) == 1 for t in tags)
                        for a in (B2, M2, B4, M4)}
    # Phase N's depth-2 Qwen4 requests: the prompt of highest acceptance over at least 256 drafted tokens
    best = []
    for f in sorted((ROOT / N_RUN / "sq1").glob(f"{M1}__rep*.json")):
        for x in json.loads(f.read_text(encoding="utf-8"))["rows"]:
            t = x.get("timings") or {}
            if (t.get("draft_n") or 0) >= PP.ACC_MIN_DRAFTED:
                best.append((t["draft_n_accepted"] / t["draft_n"], x["tag"]))
    r["n_best"] = {t for a, t in best if a == max(best)[0]}
    r["n_best_acc"] = f"{max(best)[0]:.4f}"
    # the run's manifest: the harness commit whose bench/retest_runner.py it records the sha256 of
    man = json.loads((run / "sq1" / "manifest.json").read_text(encoding="utf-8"))
    r["manifest_runner"] = (man["harness_tree_sha"]["sha"], man["runner_sha256"])
    # medians of an even count that fall on a half, which the report prints rounded to the even integer
    r["half_medians"] = {}
    for a in (B0, M0, B1, M1, B2, M2, B4, M4):
        ns = sorted(x["predicted_n"] for k, x in rows.items() if k[0] == a)
        if len(ns) % 2 == 0 and (ns[len(ns) // 2 - 1] + ns[len(ns) // 2]) % 2 == 1:
            r["half_medians"][a] = (ns[len(ns) // 2 - 1] + ns[len(ns) // 2]) // 2
    # the chains
    r["chain"] = {}
    for d in sorted((ROOT / CHAIN).glob("chain_p*_2026*")):
        log = (d / "chain.log").read_text(encoding="utf-8")
        m = re.match(r"\[(\S+ \S+)\] chain start in \S+ at ([0-9a-f]{40})", log)
        need(m is not None, f"{d.name}'s chain log has no start line")
        done = re.search(r"\] done \((?:pilot|p1) rc=(\d+)\)$", log.rstrip("\n"))
        need(done is not None, f"{d.name}'s chain log has no end line")
        ctl = re.search(r"\] p_control rc=(\d+): ", log)
        r["chain"][d.name] = (m.group(1), m.group(2), int(done.group(1)),
                              "REFUSED: the runner's tests do not pass" in log, int(ctl.group(1)) if ctl else None)
        if d.name.startswith("chain_p1_"):
            # the chain's own start is its first line; it starts the driver later, after its settle and quiet checks
            go = re.findall(r"^\[(\S+ \S+)\] p1 \(try 1\) start", log, re.M)
            need(len(go) == 1, f"{d.name}'s chain log has no single `p1 (try 1) start` line")
            r["p1_start"] = go[0]
    r["refused_tests"] = sorted(set(re.findall(r"FAIL: (\S+) \((\S+)\)", (ROOT / CHAIN / "chain_ppilot_20261217_222615"
                                                                         / "chain.log").read_text(encoding="utf-8"))))
    first_ctl = (ROOT / CHAIN / "chain_ppilot_20261218_040141" / "p_control.txt").read_text(encoding="utf-8")
    r["first_fails"] = re.findall(r"^- fails: (\S+) instance 1: its argv runs \[.*?\] and -c \['0-7'\], not ", first_ctl,
                                  re.M)
    r["first_other"] = [x for x in re.findall(r"^- fails: (.*)$", first_ctl, re.M) if "-c ['0-7']" not in x]
    # the pilots' rows: how many keep prompt_ms, a request's timing the registration says the pilot does not keep
    prow = [x for p in (FIRST_PILOT, PILOT) for f in sorted((ROOT / p / "p1").glob("*__rep0.json"))
            for x in json.loads(f.read_text(encoding="utf-8"))["rows"]]
    r["pilot_rows"] = (len(prow), sum(isinstance(x.get("prompt_ms"), (int, float)) for x in prow))
    # activity on the host: the driver's own check, the offsets' zeroing and restore, and the snapshots' processes
    r["host_activity"] = (run / "HOST_ACTIVITY.txt").read_text(encoding="utf-8").strip()
    off = (run / "offsets.txt").read_text(encoding="utf-8")
    r["zeroed_at"] = re.findall(r"^(\S+) zeroed: ", off, re.M)
    r["restored_at"] = re.findall(r"^(\S+) restored: ", off, re.M)
    r["claude"] = [sum(line.split()[4:5] == ["claude"] for line in (run / f).read_text(encoding="utf-8").splitlines()[1:])
                   for f in ("ps_start.txt", "ps_end.txt")]
    r["nvrm"] = {p: sum(bool(re.search(r"xid|nvrm", x, re.I))
                        for x in (ROOT / p / "kernel.log").read_text(encoding="utf-8").splitlines())
                 for p in (FIRST_PILOT, PILOT)}
    return r


def computed(run: Path, r: dict) -> dict:
    """The families recomputed through analysis/p_report.py's own functions: F without the blocks that hold a loop
    in their arms at two or four in flight, by the registered rule or the wider search, and T1 without he123_code.
    Each is checked to give the report's F and T1 with nothing left out."""
    with contextlib.redirect_stdout(io.StringIO()):
        data = PR.load(run)
        R = PR.analyse(run, data)
    c: dict = {}
    looped = {(a, b) for a, b, _, _ in r["loops"]} | {(h["arm"], h["block"]) for h in R["hits"] if h["counts"]}
    extra = R["hits"] + [{"arm": a, "block": b, "counts": True, "rule": "repeat", "round": "sq1", "tag": "-",
                          "unit": None} for a, b in sorted(looped)]
    fam = PR.families(data, R["failing"], R["gated"], R["kn"]["state"], extra)
    for k in ("f1", "f2", "f3", "f4"):
        e = fam[k]["clean"]
        word = NP.verdict(math.exp(e["lo"]), math.exp(e["hi"]))
        c[k.upper()] = {"m": PR.ratio(e["m"]), "lo": PR.ratio(e["lo"]), "hi": PR.ratio(e["hi"]), "blocks": e["blocks"],
                        "v": word if k in ("f1", "f2") else PR.GAIN_WORDS[word],
                        "same": PR.ratio(R["fam"][k]["est"]["m"])}
    tab, order = data["tab"], data["order"]
    vals, gone = PR.t_vals(tab, R["fam"]["out"] | {HE}, order,
                           lambda p, b: (lambda x, y: x - y if x is not None and y is not None else None)(
                               PR.lr(tab, M0, b, p), PR.lr(tab, B0, b, p)))
    e = PR.estimate(vals, gone, PP.T_LEVEL, order)
    c["T1_he"] = {"m": PR.ratio(e["m"]), "lo": PR.ratio(e["lo"]), "hi": PR.ratio(e["hi"]), "prompts": len(e["docs"]),
                  "v": NP.verdict(math.exp(e["lo"]), math.exp(e["hi"]))}
    c["T1"] = PR.ratio(R["fam"]["t1"]["est"]["m"])
    # the counterfactual, unregistered: the repeat rule read to CF_UNIT characters, every other rule as registered
    with mock.patch.object(PP, "UNIT_MAX", CF_UNIT), contextlib.redirect_stdout(io.StringIO()):
        R2 = PR.analyse(run, data)
    c["cf"] = {"counted": sorted((h["arm"], h["block"], h["tag"]) for h in R2["hits"]
                                 if h["counts"] and PR.is_mtp(h["arm"])),
               "one": sorted((h["arm"], h["block"], h["tag"]) for h in R2["hits"]
                             if PR.level(h["arm"]) == 1 and h["rule"] == "repeat"),
               "judged": [R2["fam"][k]["judged"] for k in ("f1", "f2", "f3", "f4")],
               "preds": {k[:1]: v for k, v in R2["preds"] if k[:1] in ("5", "6", "7")}}
    # the decode windows' telemetry as analysis/p_report.py at the run's commit read it: each request's window,
    # a sample counted once for every request decoding at that moment
    samples = PR.D.telemetry(run)
    recs = {k: v for k, v in data["records"].items() if isinstance(v, dict)}
    win = PR.GM.windows(tab, recs)
    c["old_tel"] = {}
    for arm in PR.ARMS:
        dec = [x for key, (dw, _) in win.items() if tab[key]["arm"] == arm for x in PR.GM.in_span(samples, *dw)]
        c["old_tel"][arm] = (sum(x["cap"] for x in dec), len(dec), PR.D.fmt(PR.mean(x["sm"] for x in dec), ".0f"),
                             PR.D.fmt(PR.mean(x["w"] for x in dec), ".0f"))
    return c


def row(f: dict, q: str) -> dict:
    need(q in f["rows"], f"the report has no {q} row")
    return f["rows"][q]


def interval(x: dict) -> str:
    return f"{x['m']} ({x['lo']} to {x['hi']})"


# ---- the texts ------------------------------------------------------------------------
def texts(run: Path, rep: str | None = None, rf: dict | None = None, cf: dict | None = None) -> dict[str, str]:
    """{where: text} for every part of the documents that states Phase P's results; `rep` stands in for the
    committed report's text, `rf` for the run's facts and `cf` for the recomputed families (the tests' doctored
    ones)."""
    report = ROOT / "analysis" / f"p_report_{run.name}.md"
    need(report.is_file(), f"no committed report {report.name}")
    rep = report.read_text(encoding="utf-8") if rep is None else rep
    f, g = facts(rep), registered()
    r = run_facts(run) if rf is None else rf
    c = computed(run, r) if cf is None else cf
    name, counted, total = f["run"]
    need(name == run.name, "the report is of another run")

    # ---- what every text leans on
    need(not f["gated"], "the report gives no verdicts")
    need(counted == total == "6400" and f["missing"] == 0 and r["retries"] == ["", ""] and f["degrade"] == [0] * 4
         and r["records"] == 64 and r["rows"] == 6400, "not every arm-run counted at its first attempt")
    need(len(f["crashes"]) == 8 and all(x[1:] == ("0", "0", "0") for x in f["crashes"]) and f["xid"] == "0",
         "a crash or an Xid line")
    need(len(f["rule"]) == 4 and all(x[2:] == ("0", "0", "not failing", "0") for x in f["rule"]),
         "an arm fails the crash rule")
    need(f["kn"] == ("holds", "0", "400"), "the known negative does not hold with no pair differing")
    t1, t2, t3 = row(f, "T1"), row(f, "T2"), row(f, "T3")
    f1, f2, f3, f4 = (row(f, k) for k in ("F1", "F2", "F3", "F4"))
    need(t1["v"] == t2["v"] == "faster" and float(t1["lo"]) > 1 and float(t2["lo"]) > 1, "T1 or T2 not faster")
    need(t3["v"] == "larger" and float(t3["lo"]) > 1, "T3 not larger")
    need(f1["v"] == f2["v"] == "faster" and float(f1["lo"]) > 1 and float(f2["lo"]) > 1, "F1 or F2 not faster")
    need(f3["v"] == f4["v"] == "smaller" and float(f3["hi"]) < 1 and float(f4["hi"]) < 1, "F3 or F4 not smaller")
    need(all(x["prompts"] == "92" and x["blocks"] == 8 for x in (t1, t2, t3))
         and all(x["blocks"] == 8 for x in (f1, f2, f3, f4)), "a comparison lost a prompt or block")
    need(all(re.search(rf"^\| {k}: [^|]*against [^|]*, the whole arm-run's rate at one in flight \|", rep, re.M)
             for k in ("F3", "F4")), "F3 and F4 are not over the whole arm-run's rate at one in flight")
    need("each verdict as a statement about the new file at depth 2 on this build" in f["decision"],
         "the report's Decision line is not the registration's")
    # the gain at one in flight that F3 and F4 divide by: MTP's whole-arm-run rate over no speculation's,
    # per block, as the report's arm-runs give them; not T2's mean over prompts
    whole = {(a, int(k)): float(v) for a, k, v in re.findall(
        r"^- sq\d+ (\S+) rep(\d+): full [0-9.]+ tok/s over [^;]*; whole ([0-9.]+) tok/s", rep, re.M)}
    one_in = ("spec-mtpe-n2-u4897f07-mtp1207", "baseline-u4897f07-mtp1207")
    need(all((a, k) in whole for a in one_in for k in range(8)), "an arm at one in flight lacks a block")
    gain_one = math.exp(sum(math.log(whole[(one_in[0], k)] / whole[(one_in[1], k)]) for k in range(8)) / 8)
    need(all(abs(float(a["m"]) / gain_one - float(b["m"])) < 2e-4 for a, b in ((f1, f3), (f2, f4))),
         "F3 and F4 are not F1 and F2 over the gain at one in flight")
    p = f["preds"]
    need(p["1"].startswith("correct: 0 of 400") and "1.4567 rounds to 1.46, within 1.42 to 1.51: correct" in p["2"]
         and p["3"].endswith(": correct") and p["4"].startswith("nothing to score")
         and p["5"] == "F1 faster: correct; F2 faster: correct" and p["6"] == "smaller: correct"
         and p["7"] == "smaller: correct", "the predictions are not scored as the text says")
    # the prompts left out of family T: each short in the thinking-off arms alone, in every block
    lo = f["left_out"]
    need(len(lo) == 8 and set(f["left_why"]) == set(lo)
         and all(re.fullmatch(rf"{re.escape(B0)}: fewer than 32 tokens \((rep\d \d+, ){{7}}rep\d \d+\); "
                              rf"{re.escape(M0)}: fewer than 32 tokens \((rep\d \d+, ){{7}}rep\d \d+\)", w)
                 for w in f["left_why"].values()), "a prompt left out of family T for another reason")
    # the time: under the registered low end, every arm-run and request run
    hours = f"{r['hours']:.2f}"
    need(float(hours) < float(g["run_lo"]), "the square did not take less than the registered estimate's low end")
    need(all(v < g["answers"] for v in r["think0_mean"].values()), "thinking-off responses not shorter than the "
         "estimate's low end assumed")
    am, ae = r["arm_min"], g["arm_est"]
    need(PR.REPEATS == 8, "the square does not have the eight blocks the text names")
    block = r["hours"] * 60 / PR.REPEATS
    off_saved = sum(float(ae[a]) - am[a] for a in (B0, M0))
    flight_saved = sum(float(ae[a]) - am[a] for a in (B2, M2, B4, M4))
    rest = block - sum(am.values())
    rows_sum = sum(float(x) for x in ae.values()) + float(g["rest_est"])
    need(abs(rest - float(g["rest_est"])) < 0.2 and all(am[a] < float(ae[a]) for a in (B0, M0, B2, M2, B4, M4))
         and all(abs(am[a] - float(ae[a])) < 0.2 for a in (B1, M1)),
         "the arm-runs' time against the estimate is not as the text says")
    # crashes: none, and the bound they give
    bd = {k: f"{bound(k):.5f}" for k in (r["mtp_n"], r["mtp_n_flight"])}
    need(r["mtp_n"] == 3200 and r["mtp_n_flight"] == 1600, "the MTP arms' requests are not 3,200, 1,600 in flight")
    need(r["kernel"].strip() == "-- No entries --", "the run's kernel log holds entries")
    need(r["limits"] == ["420.00 W"] and r["limit_reads"] == 128 and "power.limit" not in r["telemetry_cols"]
         and r["enforced"] == [("420", "start"), ("420", "after_p1")],
         "the power limit around the arm-runs is not 420 W in every read, or the telemetry records it")
    # the collapses: he123_code at thinking off by acceptance in every block, one counted repeat at four in flight
    hits = f["hits"]
    he_hits = [h for h in hits if h[1] == M0 and h[3] == HE]
    counted_h = [h for h in hits if h[5] == "counted"]
    need(len(hits) == 9 and len(he_hits) == 8 and all(h[4] == "acceptance" and h[5] == "at one in flight, listed"
                                                      for h in he_hits)
         and {int(h[2]) for h in he_hits} == set(range(8)), "he123_code's collapses are not one in every block")
    need(len(counted_h) == 1 and counted_h[0][1:5] == (B4, "0", "dolly9377_brainstorming", "repeat"),
         "the counted collapse is not the baseline's at four in flight in block 0")
    he = r["he"]
    need(len(he["drafted"]) == len(he["accepted"]) == len(he["tokens"]) == 1 and he["ends"] == {"stop"}
         and he["texts"] == 1 and HE in r["n_best"], "he123_code's response is not one response ending at stop, or "
         "not Phase N's highest acceptance")
    (he_d,), (he_a,), (he_n,) = he["drafted"], he["accepted"], he["tokens"]
    need(he_a / he_d >= PP.ACC_COLLAPSE and he_d >= PP.ACC_MIN_DRAFTED, "he123_code does not meet the acceptance rule")
    cr = r["rows_of"][(B4, 0, "dolly9377_brainstorming")]
    need(cr["predicted_n"] == PP.CAP and cr.get("finish_reason") == "length", "the counted collapse did not run to the cap")
    # the wider search: loops past 16 characters, those of the two MTP arms named
    lp = r["loops"]
    need(all(PR.level(a) > 1 for a, _, _, _ in lp), "a loop past the unit at one in flight")
    mtp_lp = [(a, b, t, u) for a, b, t, u in lp if PR.is_mtp(a)]
    need([(a, b, t) for a, b, t, _ in mtp_lp] == [(M2, 6, "dolly1294_classification"), (M4, 3, "dolly1294_classification")],
         "the loops past the unit in the MTP arms are not dolly1294's at two and four in flight")
    mtp_acc = []
    for a, b, t, _ in mtp_lp:
        x = r["rows_of"][(a, b, t)]
        tm = x.get("timings") or {}
        need(x["predicted_n"] == PP.CAP and tm.get("draft_n"), f"{a} rep{b} {t} did not loop to the cap")
        mtp_acc.append(f"{tm['draft_n_accepted'] / tm['draft_n']:.2f}")
    base_lp = [(a, b, t, u) for a, b, t, u in lp if not PR.is_mtp(a)]
    need(len(base_lp) == 2 and {t for _, _, t, _ in lp} == {"dolly1294_classification"} and {a for a, *_ in base_lp} == {B4},
         "the loops past the unit are not four on one prompt, two of them the baseline's at four in flight")
    # F with the blocks of those loops left out: the same verdicts; T1 without he123_code too
    for k, x in (("F1", f1), ("F2", f2), ("F3", f3), ("F4", f4)):
        need(c[k]["same"] == x["m"] and c[k]["v"] == x["v"], f"{k} without the looping blocks changes its verdict")
    need(c["T1"] == t1["m"] and c["T1_he"]["v"] == "faster" and c["T1_he"]["prompts"] == 91,
         "T1 without he123_code is not faster over 91 prompts")
    # the slow first tokens: all at one in flight, at depth 2, on the longest prompts
    longest = [t for t, _ in r["prompt_n"][:3]]
    sl = f["slow_list"]
    need(f["slow"][2][1] == f["slow"][4][1] == 0 and f["slow"][1][1] == len(sl) > 0
         and all(PR.is_mtp(a) and PR.level(a) == 1 for a, _, _ in sl)
         and {t for _, _, t in sl} == {longest[0], longest[2]}, "the slow first tokens are not as the text says")
    n40 = sum(t == longest[0] for _, _, t in sl)
    n40_off, n40_on = (sum(a == arm and t == longest[0] for a, _, t in sl) for arm in (M0, M1))
    need(n40_off + n40_on == n40 and [t for t, _ in r["prompt_n_off"][:3]] == longest,
         "the longest prompts' slow first tokens by thinking state")
    # the arms at one in flight each counted every prompt in every block, so their medians are over all of them
    need(r["counted"] == [len(r["prompt_n"]) * PR.REPEATS], "an arm at one in flight did not count every prompt")
    # block 0 holds the counted collapse, a loop: the F without the looping blocks leaves it out of F2
    need(0 not in c["F2"]["blocks"], "F2 without the looping blocks still reads block 0")
    # the text at two and four in flight differs between blocks
    sb = r["same_blocks"]
    need(max(sb.values()) < 10, "the text at two and four in flight is the same in every block for 10 prompts or more")
    # the pilots and chains
    ch = r["chain"]
    need(list(ch) == ["chain_p1_20261218_092029", "chain_ppilot_20261217_222615", "chain_ppilot_20261218_040141",
                      "chain_ppilot_20261218_080049"], "the chains are not the four the text names")
    c_run, c_ref, c_first, c_pilot = (ch[k] for k in ch)
    need(c_run[1] == c_pilot[1] == r["commit"] and len({c_ref[1], c_first[1], r["commit"]}) == 3
         and (c_ref[2], c_first[2], c_pilot[2], c_run[2]) == (1, 0, 0, 0) and c_ref[3]
         and not (c_first[3] or c_pilot[3] or c_run[3]) and (c_first[4], c_pilot[4]) == (1, 0),
         "the chains' commits and ends are not as the text says")
    need(len(r["refused_tests"]) == 2, "the refused chain did not fail two tests")
    need(sorted(r["first_fails"]) == sorted((B2, M2, B4, M4)) and not r["first_other"],
         "the first pilot's control failed otherwise than on taskset's -c in the four arms in flight")
    need(r["control"][0] == "pass" and r["control"][1].endswith(PILOT) and r["control"][4] == r["control"][7] == r["commit"],
         "the run's control is not a pass of the pilot on its commit")
    need(r["nvrm"] == {FIRST_PILOT: 0, PILOT: 0}, "a pilot's kernel log holds an Xid or NVRM line")

    # the deviations: what each of their sentences and rows assumes
    ot, pw = c["old_tel"], f["power"]
    need(set(ot) == set(pw) == set(PR.ARMS) and all(ot[a][:2] == pw[a][:2] for a in (B1, M1, B0, M0))
         and all(ot[a][1] > pw[a][1] for a in (B2, M2, B4, M4)),
         "the old telemetry is not the new at one in flight and more at two and four")
    need([a for a in PR.ARMS if ot[a][2:] != pw[a][2:]] == [B4],
         "the telemetry fix did not change the baseline's means at four in flight alone")
    cf = c["cf"]
    need(cf["counted"] == sorted((a, b, t) for a, b, t, _ in mtp_lp) and all(u <= CF_UNIT for *_, u in mtp_lp)
         and not any(t == "dolly1294_classification" for *_, t in cf["one"]) and cf["judged"] == [False] * 4
         and sorted(cf["preds"]) == ["5", "6", "7"]
         and all(v.count("not scored") == (2 if k == "5" else 1) and "correct" not in v and "wrong" not in v
                 for k, v in cf["preds"].items()),
         "the counterfactual is not as the text says")
    need(set(f["same"]) == {B2, M2, B4, M4} and all(sb[a] >= f["same"][a] for a in f["same"]),
         "the registered description of the text is not printed for the four arms")
    need(r["pilot_rows"][0] > 0 and r["pilot_rows"][1] == r["pilot_rows"][0], "the pilots' rows do not all keep prompt_ms")
    need(r["host_activity"].startswith("none:") and r["claude"] == [1, 1]
         and len(r["zeroed_at"]) == len(r["restored_at"]) == 1, "the host's files are not as the text says")
    said, logins = DS.sessions()[run.name], DS.journal()[run.name]["logins"]
    need(said.get("session_texts") and not said.get("unprompted_texts")
         and DS.calls(said, "session") + DS.calls(said, "agent") == 0,
         "the session's record of the run is not the messages in answer to prompts and no tool call")
    posted = [t[6:] for t in said["session_texts"]]
    need(len(logins) > 1, "the run's SSH logins are not more than one")
    need(float(g["run_lo"]) < 8, "the estimate's low end was past 8 h, where the phase would run six blocks")
    merged = datetime.datetime.fromisoformat(REG_MERGE[0].replace("Z", "+00:00"))
    need(merged < datetime.datetime.fromisoformat(c_ref[0] + "+08:00"),
         "the registration did not merge before the first pilot chain")
    own = f["own"]
    old = {a: f"{float(own[a][0]) / 1000:.2f}" for a in (B2, M2, B4, M4)}
    ok = f["off_arm"]
    need(r["p1_start"].replace("-", "").replace(":", "").replace(" ", "_") == run.name.split("_", 1)[1],
         "the chain's `p1 (try 1) start` is not the run directory's stamp")
    need(r["p1_start"] > c_run[0], "the driver started before its chain")
    need(r["manifest_runner"][0] == r["commit"], "the manifest's harness commit is not the run's")
    need(rep.splitlines()[1] == "- the runner that ran is not byte-identical to bench/retest_runner.py in this tree",
         "the line under the report's title is not the runner's note")
    hm_b0 = r["half_medians"].get(B0)
    need(hm_b0 is not None and hm_b0 == f["arm"][B0]["tokens"] and hm_b0 % 2 == 0,
         "thinking off's median without speculation is not a half the report printed as the even integer")
    runner_prs = listed(f"PR {x}" for x, _ in RUNNER_CHANGED_AFTER)
    runner_why = listed(w for _, w in RUNNER_CHANGED_AFTER)
    out: dict[str, str] = {}
    res = [RESULTS + DATE]
    res.append(para(
        f"Run `results/{run.name}`, on main at {r['commit'][:7]}, after the load pilot `{PILOT}` on the same commit,",
        "which the driver's control accepted (`p_control_check.txt`). The driver wrote env.txt at",
        f"{r['env_date'][11:19]} on {r['env_date'][:10]}, after its preflight's serial test suite, and `RUN_COMPLETE` at",
        f"{r['done'][11:19]}; its chain started at {c_run[0][11:]} and started it at {r['p1_start'][11:]}. Report:",
        f"`analysis/p_report_{run.name}.md` (`analysis/p_report.py`, which reproduces it byte for byte from the",
        "run's directory). The note under its title, that the runner that ran is not byte-identical to",
        f"bench/retest_runner.py in this tree, refers, as of {RUNNER_AS_OF[0]}, to {runner_prs}, merged after the run,",
        f"{runner_why}; the",
        f"run's manifest records the sha256 of bench/retest_runner.py at {r['manifest_runner'][0][:7]}. Grades: the run's `n_grade.json` (`analysis/n_grade.py`, after the run). The figures",
        "below that the report does not print are `analysis/p_results.py`'s. None of them is registered, and",
        "every sentence that gives a computed measurement is marked (computed, unregistered); dates, times of",
        "day, commits and the count of pilot chains, read from the files, are not. The run gives verdicts. The",
        f"registration (PR #67) merged at {REG_MERGE[0]}, as GitHub records it ({REG_MERGE[1]}), before the",
        f"first pilot chain started at {c_ref[0][11:]} on {c_ref[0][:10]} (+08:00)."))
    res.append(para(
        f"Three pilot chains ran before it. The first, on {c_ref[1][:7]} from {c_ref[0][11:]} on {c_ref[0][:10]},",
        "stopped at the driver's preflight before any request: two tests failed when the suite ran serially, as",
        "the preflight runs it, where the parallel runner had passed (fixed in PR #69). The second, on",
        f"{c_first[1][:7]} from {c_first[0][11:]} on {c_first[0][:10]}, wrote `{FIRST_PILOT}`, which the control",
        "refused in the four arms at two and four in flight: it read the CPU list of `taskset -c 0-7`, which the",
        "driver puts before the server, as the server's `-c` (fixed in PR #70, which also gave the tests' servers",
        "the driver's pinning). The pilot is kept as the record of the refusal. The third, on the run's commit",
        f"from {c_pilot[0][11:]}, wrote `{PILOT}`, which passed. Neither pilot's `kernel.log` holds an Xid or NVRM",
        f"line. The chain scripts and their logs are in `{CHAIN}`."))
    res.append(para(
        f"**Requests and crashes.** {n(int(counted))} of {n(int(total))} requests counted: eight arms, eight",
        "blocks, 100 prompts, every arm-run at its first attempt, so both retry rounds had nothing to send, and",
        "no arm-run at two or four in flight held a `Drafts may degrade` line. No server crashed and nothing",
        "hung: no P, D or O crash in any arm, and the crash rule finds none of the four MTP arms failing. This",
        f"does not show #33673 absent. By the rule the registration applies to the pilot ({g['pilot_k']} requests",
        f"without a crash rule out at 95 % only a rate above {g['pilot_bound']}, 1\x00-\x000.05^(1/n) for n requests),",
        f"the {n(r['mtp_n'])} requests of the MTP arms rule out only a per-request crash rate above",
        f"{bd[r['mtp_n']]}, and the {n(r['mtp_n_flight'])} at two and four in flight only one above",
        f"{bd[r['mtp_n_flight']]} (computed, unregistered). The run's `kernel.log` reads `--\x00No\x00entries\x00--`: that it could be",
        "read rests on the preflight's check alone. Each arm-run's power limit, nvidia-smi's `power.limit`, was",
        f"read before and after it, {r['limit_reads']} reads over the {r['records']} arm-runs, all at 420 W (computed, unregistered); the",
        "limit the driver enforced was read by the chain alone, at its start and its end, 420 W both times; the",
        "`gpu_state` files record 420 W; `telemetry.csv` has no power limit column. These and every power figure",
        "below are the board's own readings through NVML (nvidia-smi), with no external meter."))
    res.append(para(
        "**Family T's prompts.** Eight were left out, each because both thinking-off arms answered it in fewer",
        "than 32 tokens in every block; 92 remain."))
    res.append(para(
        "**Known negative.** It holds: of the 400 pairs of arm and prompt at one in flight, each judged on its",
        "eight blocks, none had a text that differed between blocks."))
    res.append(para(
        f"**T** ({t1['level']} %), over 92 prompts and eight blocks. T1, thinking off, depth 2 against no",
        f"speculation: {interval(t1)}: faster. T2, thinking on: {interval(t2)}: faster. T3, T1's ratio over",
        f"T2's: {interval(t3)}: larger; MTP's gain at depth 2 is larger with thinking off. Thinking off's",
        f"responses are shorter: median {f['arm'][B0]['tokens']} and {f['arm'][M0]['tokens']} tokens without",
        f"speculation and at depth 2, against {f['arm'][B1]['tokens']} and {f['arm'][M1]['tokens']} with thinking",
        f"on, each a median over all {len(r['prompt_n'])} prompts' requests, not T's {t1['prompts']}, and T3",
        "compares two gains each over its own state's text. A median is the report's: of an even",
        "count it can fall on a half, which the report's format rounds to the even integer, not half up as",
        f"the predictions are scored; thinking off's {f['arm'][B0]['tokens']} without speculation is such a median",
        f"(half up, {hm_b0 + 1}; computed, unregistered)."))
    res.append(para(
        f"**F** ({f1['level']} %), the arm-run the unit, over eight blocks. F1, two in flight, the rate while the",
        f"server is full: {interval(f1)}: faster. F2, four in flight: {interval(f2)}: faster. F3, F1's ratio over",
        f"the whole arm-run's at one in flight: {interval(f3)}: smaller. F4, F2's over the same: {interval(f4)}:",
        "smaller. Each interval is over blocks alone and, as registered, holds for these 100 prompts in the",
        "file's order. As registered, the time between requests is unmasked at one in flight and partly masked at two",
        "and four, which moves F3 and F4 toward 1. The load at two and four in flight is closed-loop at a fixed",
        "concurrency: each worker sends its next request when its last one ends; it is neither MLPerf's Server",
        "scenario, with Poisson arrivals, nor its Offline one. The registered description of the text at two and",
        "four in flight, the share of prompts whose text was the same in every block and the same as the arm's",
        f"at one in flight: {listed(str(f['same'][a]) for a in (B2, M2, B4, M4))} of 100 prompts (no speculation and",
        "depth 2 at two, then at four; the report's). The same in every block alone:",
        f"{listed(str(sb[a]) for a in (B2, M2, B4, M4))} (computed, unregistered). Either way F compares different token",
        "sequences in different blocks."))
    cl = f["clean"]
    res.append(para(
        "**Collapses.** One counted: the baseline at four in flight in block 0 on `dolly9377_brainstorming`, a",
        f"phrase repeated to the cap of {n(PP.CAP)} tokens. A collapse holds back an F only in its MTP arm, so F2",
        f"and F4 are judged with it; with block 0 left out they are {cl['F2'][0]} ({cl['F2'][1]} to {cl['F2'][2]})",
        f"and {cl['F4'][0]} ({cl['F4'][1]} to {cl['F4'][2]}) over {cl['F2'][3]} blocks. Listed and not counted, as",
        f"every collapse at one request in flight: depth 2 with thinking off on `{HE}` in all eight blocks, by",
        f"the acceptance rule, {he_a} of {he_d} drafted tokens accepted in each block (the counts computed, unregistered). It is not a loop: the same response of",
        f"{he_n} tokens (computed, unregistered), ending at stop, in every block, and in Phase N, with Qwen4's file",
        f"at depth 2, it was the prompt of highest acceptance among requests that drafted at least {PP.ACC_MIN_DRAFTED} tokens",
        f"({r['n_best_acc']}). It stays in family T; without it T1 is {c['T1_he']['m']} ({c['T1_he']['lo']} to",
        f"{c['T1_he']['hi']}) over {c['T1_he']['prompts']} prompts, faster (computed, unregistered)."))
    res.append(para(
        "**Unregistered: loops the detector did not count.** The registered repeat rule reads units of 1 to",
        f"{PP.UNIT_MAX} characters. The search with units of {PP.UNIT_MAX + 1} to {LOOP_MAX} characters is not",
        f"registered: it was written after the run, in {AFTER}. It finds two more loops to the cap in the MTP",
        "arms, both on `dolly1294_classification`: at two in flight in block",
        f"{mtp_lp[0][1]}, a unit of {mtp_lp[0][3]} characters, and at four in block {mtp_lp[1][1]}, {mtp_lp[1][3]};",
        f"they accepted {listed(mtp_acc)} of their drafted tokens, against {f['accepted'][M2]} and",
        f"{f['accepted'][M4]} of all drafted tokens in their arms (computed, unregistered). The baseline at four in flight holds",
        f"{len(base_lp)} more, on the same prompt, in blocks {listed(str(b) for _, b, _, _ in base_lp)}, units of",
        f"{listed(str(u) for *_, u in base_lp)} characters (computed, unregistered). They are the counted one's kind",
        "of failure. With every block that holds a loop, counted or not, in one of an F's arms left out, F1 is",
        f"{c['F1']['m']} ({c['F1']['lo']} to {c['F1']['hi']}) over {len(c['F1']['blocks'])} blocks, F2 {c['F2']['m']}",
        f"({c['F2']['lo']} to {c['F2']['hi']}) over {len(c['F2']['blocks'])}, F3 {c['F3']['m']} and F4",
        f"{c['F4']['m']}, each with its verdict unchanged (computed, unregistered). Had the repeat rule read units",
        f"of up to {CF_UNIT} characters, both MTP loops would have been collapses (computed, unregistered).",
        "`dolly1294_classification` collapses in no response at one in flight by either search, so neither would",
        "have been exempt; by Collapse no F would have been judged, and predictions 5 to 7 would not have been",
        f"scored. The verdicts stand by the rule as registered, units of 1 to {PP.UNIT_MAX} characters."))
    res.append(para(
        "**Predictions.** 1, the known negative holds: correct. 2, T2 faster and rounding to 1.42 to 1.51:",
        f"correct, {t2['m']} rounds to 1.46. 3, T1 faster: correct. 4: nothing to score. 5, F1 and F2 faster:",
        "correct. 6, F4 below 1: correct. 7, F3 below 1: correct."))
    res.append(para(
        "**Described, not judged.** Thinking off against thinking on without speculation, per prompt:",
        f"{f['off'][0]} ({f['off'][1]} to {f['off'][2]}), over different text; over the first k tokens of both",
        f"responses {f['off_k'][0]} ({f['off_k'][1]} to {f['off_k'][2]}). A whole response took a median of",
        f"{ok[B0][1]} ms with thinking off against {ok[B1][1]} ms with thinking on, whose first answer chunk",
        f"came at {ok[B1][2]} ms over the {ok[B1][3]} requests that had one ({ok[B1][4]} had none). Each request's",
        "own decode rate at two and four in flight, median, per prompt and pooled: no speculation",
        f"{own[B2][0]}, {own[B2][1]} and {own[B2][2]} tok/s at two, {own[B4][0]}, {own[B4][1]} and {own[B4][2]} at",
        f"four; depth 2 {own[M2][0]}, {own[M2][1]} and {own[M2][2]} at two, {own[M4][0]}, {own[M4][1]} and",
        f"{own[M4][2]} at four. Drafted tokens accepted: {f['accepted'][M1]} at one in flight with thinking on,",
        f"{f['accepted'][M0]} with thinking off, {f['accepted'][M2]} and {f['accepted'][M4]} at two and four; by",
        f"draft position {f['by_pos'][M1][0]} and {f['by_pos'][M1][1]} at one in flight with thinking on. Tokens a",
        f"verification step at one in flight, {f['step'][M1][0]} with thinking on and {f['step'][M0][0]} with it",
        f"off, a step costing {f['step'][M1][1]} and {f['step'][M0][1]} times the baseline's time per token; at two",
        "and four in flight the log prints no step count for a request, only its task's mean accepted length, and",
        "none was derived. Every arm-run's queue was the prompt",
        f"file's order. At one in flight {f['slow'][1][1]} requests' first streamed token came later than 3 times",
        f"the median, all at depth 2, {n40} of them on `{longest[0]}`, {n40_off} with thinking off and {n40_on} with it",
        f"on, whose prompt, {r['prompt_n_off'][0][1]} and {r['prompt_n'][0][1]} tokens, is the longest, and the rest on",
        f"`{longest[2]}`, the third longest (the prompts' lengths and the split computed, unregistered): prompt",
        "processing; none at two or four."))
    res.append(para(
        "**Lines of the report fixed after the verdicts were printed.** The report at",
        f"{r['commit'][:7]} printed the families, the verdicts and the predictions in the same output as the two",
        "lines below, and, by the operator's account, that output was read before any fix; no file records when,",
        f"since the fixes and the run's data were committed together in {AFTER}. No verdict or prediction reads",
        "either line. Each request's own decode",
        "rate at two and four in flight printed tokens per millisecond labelled tok/s",
        f"({listed(old[a] for a in (B2, M2, B4, M4))}; computed, unregistered); it is now tokens per second. The decode windows' clocks,",
        "power and power cap counted a telemetry sample once for every request decoding at that moment, so at two",
        "and four in flight a sample counted up to two or four times. As `analysis/p_report.py` at",
        f"{r['commit'][:7]} prints them on the run's directory, the power cap held in",
        f"{listed(f'{ot[a][0]} of {n(ot[a][1])}' for a in (B2, M2, B4, M4))} samples (computed, unregistered); each sample now counts once in its",
        f"arm-run, so the power cap holds in {listed(f'{pw[a][0]} of {n(pw[a][1])}' for a in (B2, M2, B4, M4))}",
        "samples (no speculation and depth 2 at two, then at four). The fix also changed the baseline's clock and",
        f"power means at four in flight, from {ot[B4][2]} MHz and {ot[B4][3]} W to {pw[B4][2]} and {pw[B4][3]}; the",
        "other arms' are the same as printed (computed, unregistered). Items the registration lists as described and the report lacked",
        f"were added at the same time, in {AFTER}, each defined then: thinking off against on over the first k",
        "tokens, each request's own rate per prompt and pooled, acceptance by draft position, a step's tokens and",
        "cost, and the queue order; none is judged."))
    res.append(para(
        "**The harness's reading of a rule changed after the verdicts were printed.** Family T's left-out rule in the harness at",
        f"{r['commit'][:7]}, written before any data ({HARNESS}), read the four arms at one in flight alone; it",
        f"now reads every counted request, as Rules states it ({AFTER}). The sentence of the rule in Rules is",
        f"unchanged since the registration's first commit, {REGISTERED}, and the registration's text since its",
        f"merge, {REG_MERGE[1]}. Every reason for each prompt left out comes from the two thinking-off arms, so the",
        "same eight prompts are left out under either reading, and the families and verdicts are the same."))
    res.append(para(
        "**Registered contingencies that did not arise.** Both retry rounds had nothing to send; no `Drafts may",
        "degrade` line appeared at two or four in flight; the changes to Phase I's crash classes had no crash to",
        f"apply to; and the six-block fallback was not used, the estimate's low end being {g['run_lo']} h."))
    gr = f["grades"]
    res.append(para(
        f"**The grades.** HumanEval passed: {gr[B1][3]} and {gr[M1][3]} of 80 at one in flight with thinking on (no",
        f"speculation, then depth 2), {gr[B0][3]} and {gr[M0][3]} with thinking off, {gr[B2][3]} and {gr[M2][3]} at",
        f"two in flight, {gr[B4][3]} and {gr[M4][3]} at four. GSM8K lenient: {gr[B1][1]} of 80 in every arm; strict",
        f"{min(x[0] for x in gr.values())} to {max(x[0] for x in gr.values())}."))
    res.append(para(
        f"**Time.** The square took {hours} h from its first server's start to its last answer (computed, unregistered), under",
        f"the registered estimate of {g['run_lo']} to {g['run_hi']} h; all {r['records']} arm-runs and",
        f"{n(r['rows'])} requests ran. Thinking-off responses ran shorter than the estimate's low end assumed: a",
        f"mean of {round(r['think0_mean'][B0])} and {round(r['think0_mean'][M0])} tokens without speculation and at",
        f"depth 2, against Phase N's answers' {g['answers']} (computed, unregistered). A block's time here is the square's, from its first",
        f"server's start to its last answer, over its eight blocks: {block:.1f} min, against the estimate's",
        f"{g['block_lo']}, {float(g['block_lo']) - block:.1f} min less (computed, unregistered). The two thinking-off",
        f"arms took {off_saved:.2f} min a block less than estimated, {am[B0]:.2f} and {am[M0]:.2f} min an arm-run",
        f"against {ae[B0]} and {ae[M0]}, and the four arms in flight {flight_saved:.2f} min less, {am[B2]:.2f},",
        f"{am[M2]:.2f}, {am[B4]:.2f} and {am[M4]:.2f} min against {ae[B2]}, {ae[M2]}, {ae[B4]} and {ae[M4]} (no",
        "speculation and depth 2 at two, then at four); the two arms with thinking on at one in flight took",
        f"{am[B1]:.2f} and {am[M1]:.2f} min, as estimated ({ae[B1]} and {ae[M1]}) (computed, unregistered). The rest of a block, the",
        f"time between arm-runs, the servers' stops, starts and warm-ups, took {rest:.1f} min, as estimated ({g['rest_est']}); the estimate's",
        f"rows, each rounded, add to {rows_sum:.1f} min (computed, unregistered). An arm-run here is its first request's start to its last",
        "answer, the mean over its blocks. The estimate decided only the number of blocks, eight, before any",
        "data; no registered rule changed because of the time."))
    res.append(para(
        "**Activity on the host.** `HOST_ACTIVITY.txt` found none of the processes it looks for outside the",
        "driver's tree, at the start or the end. One Claude Code process was running at both snapshots",
        "(`ps_start.txt`, `ps_end.txt`): the operator's agent session, which by the operator's session logs made",
        f"no tool call during the run and posted messages at {listed(posted)}, in answer to prompts the operator",
        f"entered (`docs/session_activity.json`). The host's journal shows {len(logins)} SSH logins of the owner's",
        "account open during the run (`docs/host_journal.json`); what ran in them is not recorded. The driver",
        f"zeroed the clock offsets at {r['zeroed_at'][0][11:19]} and restored them at {r['restored_at'][0][11:19]}",
        "(`offsets.txt`)."))
    res.append(para(
        "**Decision.** None, as registered: no outcome changes a setting of later phases. Each verdict is a",
        "statement about the new file at depth 2 on Phase N's build; the README's setting for thinking off and",
        "requests in flight, the old file at depth 1, stands and was not run here."))
    # the deviations, one row a change made to what the registration states or a reading of what it does not
    commit7, after = r["commit"][:7], "after the verdicts were printed and, by the operator's account, read"
    rows = [
        ("each request's own decode rate at two and four in flight, per prompt and pooled (described)",
         f"its median, printed in tokens per millisecond labelled tok/s ({listed(old[a] for a in (B2, M2, B4, M4))}), "
         "now in tokens per second; the per-prompt and pooled rates added",
         "the exponential of a log rate in tokens per millisecond was not multiplied by 1,000", after, AFTER,
         "none: no verdict or prediction reads it", "yes"),
        ("clocks and power in decode windows (described)",
         "each telemetry sample counted once in its arm-run, not once for every request decoding at that moment",
         "at two and four in flight a sample was counted up to two or four times", after, AFTER,
         "the power cap's counts at two and four in flight and the baseline's means at four; no verdict reads them",
         "yes"),
        ("thinking off against on over the first k tokens; the queue order that ran; "
         "acceptance by draft position, tokens a step and step cost (described)",
         "added, each defined then; tokens a step and step cost at one in flight only: at two and four the log "
         "prints no step count for a request, only its task's mean accepted length, and none was derived",
         f"the report at {commit7} lacked them", after, AFTER, "described only",
         f"no: the report at {commit7} printed none of them"),
        ("a prompt is left out of family T if any counted request for it fails the 32-token or ending rule (Rules)",
         f"every counted request read; the harness at {commit7}, written before any data ({HARNESS}), read the "
         "four arms at one in flight alone", f"the harness did not follow Rules, whose sentence is unchanged since {REGISTERED}", after, AFTER,
         "none: the same eight prompts and the same verdicts either way", "yes"),
        (f"none: the repeat rule reads units of 1 to {PP.UNIT_MAX} characters (Collapse)",
         f"a search with units of {PP.UNIT_MAX + 1} to {LOOP_MAX} characters, unregistered",
         "a recompute after the run found loops with longer units", after, AFTER,
         f"none by the registered rule; read to {CF_UNIT} characters, no F would have been judged", "yes"),
        ("Collapse lists every collapse in an MTP arm and reads the 1-in-flight thinking-on responses only as "
         "evidence for an exemption; it states no effect of a collapse at one in flight on family T",
         "listed, not counted; the registration counts a collapse only at two and four in flight, where it gates F",
         "the registration states no effect of a collapse at one in flight on any family", "before any data", HARNESS,
         f"`{HE}` stays in family T", "yes: T1 with and without it"),
        ("the pilot keeps counts and the checks' outcomes, not the timings of a request (Load pilot)",
         f"each pilot row keeps prompt_ms: {r['pilot_rows'][1]} of the two pilots' {r['pilot_rows'][0]} rows",
         "Phase G's pilot row, which keeps it to update the cost and the limits, was inherited", "before any data",
         PILOT_ROW, "none: the pilot enters no verdict", "not applicable"),
    ]
    need(all("|" not in x for row_ in rows for x in row_), "a cell of the deviations holds a pipe")
    res.append(DEVIATIONS)
    res.append(para(
        "One row a change made to what the registration states, or a reading of what it does not state. The",
        f"report at {commit7} prints the families, the verdicts and the predictions the same as the committed",
        "report."))
    res.append("\n".join(["| registered text | what was done | reason | timing | commit | effect | both readings "
                          "shown |", "|---|---|---|---|---|---|---|"] + ["| " + " | ".join(x) + " |" for x in rows]))
    out["PREREGISTRATION.md, the results"] = "\n\n".join(res)

    sec = [README_HEADING]
    sec.append(para(
        "Phase P ran Qwen4's new file on Phase N's build, upstream llama.cpp at",
        f"{PP.BUILD_COMMIT[:9]}, without speculation and with MTP at depth 2: one request at a time with thinking",
        "on and with thinking off, and two and four requests in flight with thinking on, each slot keeping 16,384",
        f"tokens. Phase H's 100 prompts, streamed, responses of up to {n(PP.CAP)} tokens, eight blocks, at stock",
        "clocks and 420 W. It was registered to change no setting."))
    need(len(f["same"]) == 4 and all(a.endswith(("-c2", "-c4")) for a in f["same"]),
         "the arms in flight whose text is compared are not the four")
    sec.append(para(
        f"All {n(int(counted))} requests counted, none crashed, and the known negative held: every arm at one in",
        "flight gave each prompt the same text in every block. One request at a time, depth 2 decoded",
        f"{t1['m']} times as fast as no speculation with thinking off (T1) and {t2['m']} with thinking on (T2); the",
        f"gain with thinking off was {t3['m']} times the gain with thinking on, larger (T3). These three are over",
        f"{t1['prompts']} of the prompts; {len(lo)} that ended under 32 tokens with thinking off are left out. T3",
        "compares two gains, each over its own state's text, and thinking off's text was shorter."))
    sec.append(para(
        f"With two and four requests in flight the server, while full, ran {f1['m']} and {f2['m']} times as fast "
        "with MTP as without",
        "(F1, F2). The gain with one request in flight, read over the whole arm-run so that prompt processing and",
        f"the gaps between requests count, was {gain_one:.4f}. The gains at two and four are {f3['m']} and {f4['m']}",
        f"of it (F3, F4), smaller. With two or four in flight, only {min(f['same'].values())} to",
        f"{max(f['same'].values())} of the 100 prompts got in every block the text the same setting gave one at a",
        "time, so F3 and F4 compare different text. Every scored prediction held."))
    sec.append(para(
        "These are statements about the new file at depth 2 on this build. No crash in",
        f"{n(r['mtp_n'])} requests of the MTP arms rules out at 95 % only a per-request rate above {bd[r['mtp_n']]}",
        "(unregistered), so it does not show #33673 absent. One collapse counted, a phrase repeated to the cap in a baseline",
        f"response at four in flight; without its block F2 is {cl['F2'][0]} and F4 {cl['F4'][0]}. An unregistered",
        "search found four more loops to the cap with units longer than the detector's",
        f"{PP.UNIT_MAX} characters, all on one prompt: two in the",
        f"MTP arms, units of {listed(str(u) for *_, u in mtp_lp)} characters, and two in the baseline at four in",
        f"flight, {listed(str(u) for *_, u in base_lp)}. Without the blocks that hold loops F1 is {c['F1']['m']}",
        f"over {len(c['F1']['blocks'])} blocks and F2 {c['F2']['m']} over {len(c['F2']['blocks'])} (unregistered), the",
        "same verdicts. Had the detector read units of up to",
        f"{CF_UNIT} characters, both MTP loops would have counted and no F would have been judged (unregistered).",
        "Thinking off's responses were",
        f"shorter (median {f['arm'][B0]['tokens']} tokens against {f['arm'][B1]['tokens']}, over all",
        f"{len(r['prompt_n'])} prompts). The square took {hours} h",
        f"(unregistered), under the registered {g['run_lo']} to {g['run_hi']} h. Two lines of the report and the",
        "harness's reading of one rule were changed, and five described items added, after the verdicts were printed, and the longer-loop",
        "search is not registered;",
        f"[the deviations]({DEVIATIONS_ANCHOR}) list each. No setting changed with this phase: the settings then",
        "for thinking off and requests in flight, the old file at depth 1, were not run here.", DS.r_moved()))
    sec.append(para(
        "These rates were measured at stock clocks, so they are not comparable with Phases A to F.",
        f"[Verdicts and caveats](PREREGISTRATION.md#phase-p-results-{DATE}),",
        f"[report](analysis/p_report_{run.name}.md), [raw data](results/{run.name})."))
    out["docs/phases/p.md, the Phase P section"] = "\n\n".join(sec)
    out["docs/phases/README.md, the row of phases"] = (
        f"| [P]({ANCHOR}) | What does MTP's gain at depth 2 become with thinking off, and with two and four requests "
        f"in flight? | Larger with thinking off: {t1['m']} against {t2['m']} with thinking on, a ratio of {t3['m']}, "
        "each gain over its own state's text. "
        f"With requests in flight depth 2 stays faster, {f1['m']} at two and {f2['m']} at four while the server is "
        f"full; those gains are {f3['m']} and {f4['m']} of the gain at one, {gain_one:.4f}, which is read over the "
        "whole arm-run. The new file at depth 2 on Phase N's build; no setting changes. |")
    out["docs/findings.md, what it found"] = para(
        "- **MTP at depth 2 gained more with thinking off and less with requests in flight.** One request at a",
        f"time, {t1['m']} times no speculation with thinking off and {t2['m']} with it on, each over its own text.",
        f"At two and four in flight, the full server ran {f1['m']} and {f2['m']} times as fast with MTP: that is",
        f"{f3['m']} and {f4['m']} of the gain at one in flight, {gain_one:.4f}, which is read over the whole arm-run,",
        "prompt processing and the gaps between requests included, and is not the mean over prompts above.",
        "These in-flight verdicts rest on the registered loop detector: reading repeated units of",
        f"up to {CF_UNIT} characters instead of {PP.UNIT_MAX}, none would be judged (unregistered).", f"[P]({ANCHOR})",
        indent="  ")
    return LY.place(out)


@functools.lru_cache(maxsize=None)
def _printed(run: Path) -> tuple:
    return tuple(texts(run).items())


def printed(run: Path) -> dict[str, str]:
    """texts(run) from the committed files, computed once a process: the other phases' tests take Phase P's
    parts out of the README with it."""
    return dict(_printed(Path(run)))


def main(argv: list[str]) -> int:
    if len(argv) != 1:
        raise SystemExit("usage: p_results.py results/p1_<stamp>")
    run = Path(argv[0])
    run = run if run.is_absolute() else ROOT / run
    for name, text in printed(run).items():
        print(f"<!-- {name} -->\n{text}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
