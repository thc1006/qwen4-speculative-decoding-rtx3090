"""Phase K's results as the documents state them.

Prints PREREGISTRATION.md's "### Phase K results" subsection, Phase K's
page under docs/phases/ and every other part of the documents that names Phase K, and
docs/xid_findings.md's Phase K paragraph, from three sources: the run's
committed report (analysis/k_report_<run>.md, which analysis/k_report.py
reproduces byte for byte from the run's directory), the run's own files, and
Phase K's registration (its section of PREREGISTRATION.md before the results).
Phase M's and Phase I's committed reports give the request counts of those
phases that the shared parts quote. Every figure comes from them, and so does
every direction and verdict word: where a sentence's shape assumes a
direction, an order or a verdict, the script checks the figures against it and
stops when they do not fit, rather than print a sentence the data do not
support.

The parts that list the phases run at stock clocks, their crashes, the
card's row and what the results do not cover name Phase K with the earlier
phases; this script prints them. analysis/j_results.py prints the parts that
name Phase J without Phase K, analysis/i_results.py those that name Phase I
alone, and analysis/m_results.py those that name Phase M alone.

Phase K takes no decision: nothing here says more than the registered verdicts
and what the registration's "Decision" has the README report. What the report
describes and does not judge is labelled so.

tests/test_k_results.py holds each committed text to this output byte for
byte.

    python3 analysis/k_results.py results/k1_20261214_155230
"""
from __future__ import annotations

import functools
import json
import re
import sys
import textwrap
from datetime import datetime
from pathlib import Path

import disclosures as DS
import j_results as JRS
import k2_predictions as K2
import k_report as KR
import layout as LY

ROOT = Path(__file__).resolve().parents[1]
DATE = "2026-12-15"
RESULTS = "### Phase K results, "
README_HEADING = "# K: the power limit, decode rate and board energy"
ANCHOR = "#k-the-power-limit-decode-rate-and-board-energy"
PIECES = ROOT / "analysis" / "h_prompts_pieces.md"
WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten",
         16: "sixteen", 20: "twenty"}
BASE = K2.BASE
N1, N2, N3 = K2.DEPTHS
ARMS = tuple(K2.ARMS)
LIMITS = tuple(K2.LIMITS)
CAPPED = tuple(K2.CAPPED)
REF = K2.REF
LOW = min(LIMITS)
NAME = {a: K2.name(a) for a in ARMS}
BY_NAME = {v: k for k, v in NAME.items()}
STOCK = "G, H, M, I, J, K, N, P, Q, R, S, T and V"  # the phases at stock clocks, as stock_phases() reads them
RATIO = r"([0-9.]+) \[([0-9.]+), ([0-9.]+)\]"
UNIT = re.compile(r"(\d) (W|MHz|J|C|h|s|%|MiB)\b")
LESS, MORE, FASTER, SLOWER, NOT = "less energy per token", "more energy per token", "faster", "slower", "not shown"


def need(ok: bool, why: str) -> None:
    """The words printed assume this; when the figures do not fit them, stop."""
    if not ok:
        raise SystemExit(f"k_results: the text does not fit the data: {why}")


def joined(text: str) -> str:
    return " ".join(text.split())


def para(*sentences: str, initial: str = "", indent: str = "") -> str:
    """Sentences joined and wrapped at 78 columns; no line may start what Markdown reads as a list,
    heading, table row or quote."""
    # a number and its unit stay on one line
    text = UNIT.sub("\\1\x00\\2", " ".join(sentences))
    text = textwrap.fill(text, 78, initial_indent=initial, subsequent_indent=indent,
                         break_long_words=False, break_on_hyphens=False).replace("\x00", " ")
    for line in text.split("\n")[1:]:
        s = line[len(indent):]
        need(not re.match(r"(- |\* |\+ |\d+[.)] |#{1,6} |\||>)", s), f"a wrapped line reads as Markdown: {s[:30]!r}")
    return text


def listed(xs: list[str]) -> str:
    """'a', 'a and b', 'a, b and c'."""
    xs = list(xs)
    return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]


def span(xs: list[str]) -> str:
    """'a' when every one is a, else 'least to most'."""
    lo, hi = min(xs, key=float), max(xs, key=float)
    return lo if float(lo) == float(hi) else f"{lo} to {hi}"


def watts(xs) -> str:
    return listed([str(x) for x in xs]) + " W"


# ---- the report -----------------------------------------------------------------------
def facts(rep: str) -> dict:
    """The figures the documents quote, as the report prints them."""
    f: dict = {}

    def one(pat: str, text: str = rep, flags: int = re.M):
        m = re.search(pat, text, flags)
        need(m is not None, f"the report has no line matching {pat[:60]!r}")
        return m

    def part(a: str, b: str | None) -> str:
        need(a in rep and (b is None or b in rep[rep.index(a):]), f"the report has no part {a!r}")
        i = rep.index(a)
        return rep[i:rep.index(b, i)] if b else rep[i:]

    def arm(x: str) -> str:
        need(x in BY_NAME, f"an arm the text does not know: {x!r}")
        return BY_NAME[x]
    f["run"] = one(r"^# Phase K: the power limit, decode rate and board energy \((\S+)\)$").group(1)
    f["gated"] = "\nNo verdicts" in rep
    f["notes"] = "\n## Notes" in rep
    m = one(r"question 1 ([0-9.]+) %, question 2 one-sided ([0-9.]+) %, question 3 ([0-9.]+) % and one-sided "
            r"([0-9.]+) % for the limit of least energy, the known negative (\d+) % within ([0-9.]+) to ([0-9.]+), the "
            r"readings' agreement ([0-9.]+) %, (\d) of (\d) passes, at most (\d+) prompts out\.$")
    f["levels"] = dict(zip(("q1", "q2", "q3", "q3_least", "kn", "kn_lo", "kn_hi", "tol", "min_passes", "passes",
                            "max_out"), m.groups()))
    f["crash"] = {(arm(a), int(lim)): (int(own), int(un), int(base), p, fails) for a, lim, own, un, base, p, fails in
                  re.findall(r"^\| ([a-z0-9 ]+) \| (\d+) \| (\d+) \| (\d+) \| (\d+) \| ([0-9.]+|-) \| (.*?) \|$",
                             part("## The crash rule", "## The known negative"), re.M)}
    kn = part("## The known negative", "## Question 1")
    f["kn_state"] = one(r"^Each arm's rate in block (\d+) over block (\d+), both at 420 W, per prompt; (.*)\.$",
                        kn).groups()
    f["kn"] = {arm(a): {"n": int(n), "ratio": r, "lo": lo, "hi": hi, "within": w} for a, n, r, lo, hi, w in
               re.findall(rf"^\| ([a-z0-9 ]+) \| (\d+) \| {RATIO} \| (yes|no|not judged) \|$", kn, re.M)}
    f["ends"] = {arm(a): {"counter": c, "field": fl, "req": (r, lo, hi)} for a, c, fl, r, lo, hi in
                 re.findall(rf"^\| ([a-z0-9 ]+) \| ([0-9.]+) \| ([0-9.]+) \| {RATIO} \|$", kn, re.M)}
    row = rf"\| {RATIO} \| ([^|]+) \| {RATIO} \| {RATIO} \| (\d) \| ([^|]+) \|$"

    def comp(g: tuple) -> dict:
        return {"rate": g[0], "lo": g[1], "hi": g[2], "v": g[3], "ec": g[4:7], "ef": g[7:10], "passes": int(g[10]),
                "ev": g[11]}
    f["q1"] = {(arm(a), arm(c), int(lim)): comp(g) for a, c, lim, *g in re.findall(
        r"^\| ([a-z0-9 ]+) against ([a-z0-9 ]+) at (\d+) W " + row, part("## Question 1", "## Question 2"), re.M)}
    f["q2"] = {int(lim): (r, e) for lim, r, e in re.findall(r"^\| (\d+) \| ([^|]+) \| ([^|]+) \|$",
                                                             part("## Question 2", "## Question 3"), re.M)}
    q3 = part("## Question 3", "## The outcomes")
    f["q3"] = {(arm(a), int(lim)): comp(g) for a, lim, *g in re.findall(
        r"^\| ([a-z0-9 ]+) at (\d+) W against 420 W " + row, q3, re.M)}
    f["bends"] = {arm(a): (h, le) for a, h, le in re.findall(
        r"^\| (no speculation|depth \d) \| ([^|]+) \| ([^|]+) \|$", q3[q3.index("| arm | highest limit"):], re.M)}
    to = one(r"^Limits below 420 W whose energy per token is shown lower with the rate not shown more than 2 % lower: "
             r"(.*)\.$", q3).group(1)
    f["trade"] = [] if to == "none" else [(arm(a), int(lim)) for a, lim in re.findall(r"([a-z0-9 ]+?) at (\d+) W(?:, |$)",
                                                                                     to)]
    f["outcomes"] = re.findall(r"^- (.*)$", part("## The outcomes", "## The readings"), re.M)
    rd = part("## The readings", "## Controls (described)")
    f["readings"] = {(int(lim), arm(a)): (int(n), mean, lo, hi, int(out)) for lim, a, n, mean, lo, hi, out in re.findall(
        r"^\| (\d+) \| ([a-z0-9 ]+) \| (\d+) \| ([-+0-9.]+) % \| ([-+0-9.]+) % \| ([-+0-9.]+) % \| (\d+) \|$", rd, re.M)}
    f["outside_n"] = int(one(r"^Windows whose readings differ by more than [0-9.]+ %, left without an energy figure: "
                             r"(\d+)\.$", rd).group(1))
    f["outside"] = [(b, arm(a), int(lim), c, fl, r) for b, a, lim, c, fl, r in re.findall(
        r"^- (b\d\d) ([a-z0-9 ]+) at (\d+) W: counter ([0-9.]+) J, field 186 ([0-9.]+) J, counter over field ([0-9.]+)$",
        rd, re.M)]
    f["nofig"] = int(one(r"^Windows without an energy figure: (\d+)\.$", rd).group(1))
    ctl = part("## Controls (described)", "## Described")
    f["text"] = {(arm(a), int(lim)): (int(s), int(n)) for a, lim, s, n in re.findall(
        r"^- ([a-z0-9 ]+) at (\d+) W: (\d+) of (\d+)$", ctl, re.M)}
    f["over"] = int(one(r"^Capped windows whose mean field-186 power exceeds their limit: (\d+)\.$", ctl).group(1))
    des = part("## Described", "## The predictions")
    f["floors"] = one(r"^The floor, field 186's mean over 30 s at P8 with no server: floor 1 ([0-9.]+) W, floor 2 "
                      r"([0-9.]+) W\.$", des).groups()
    en = des[des.index("Energy per token by limit and arm"):des.index("The board in the requests' decode windows")]
    f["energy"] = {(int(r[0]), arm(r[1])): r[2:] for r in re.findall(
        r"^\| (\d+) \| ([a-z0-9 ]+) \| " + r" \| ".join([r"([0-9.]+)"] * 10) + r" \|$", en, re.M)}
    heat = r"^\| (\d+) \| ([a-z0-9 ]+) \| ([0-9.]+) \| (\d+) \| (\d+) \| (\d+) \| (\d+) \| (\d+) \| ([0-9.]+) \| " \
           r"([0-9.]+) \| ([0-9.]+) \| ([0-9.]+) \| ([0-9.]+) \|$"

    def heat_rows(text: str) -> dict:
        return {(int(r[0]), arm(r[1])): {"w": r[2], "rows": int(r[3]), "cap": int(r[4]), "sw": int(r[5]),
                                         "hw": int(r[6]), "brake": int(r[7]), "c": r[8], "cmax": r[9], "fan": r[10],
                                         "sm": r[11], "mem": r[12]} for r in re.findall(heat, text, re.M)}
    f["decode"] = heat_rows(des[des.index("The board in the requests' decode windows"):
                                des.index("Questions 1 and 3 without each block's first arm-run")])
    sens = des[des.index("Questions 1 and 3 without each block's first arm-run"):des.index("Each block's settling:")]
    f["sens_q1"] = {(arm(a), arm(c), int(lim)): r for a, c, lim, r in re.findall(
        r"^\| ([a-z0-9 ]+) against ([a-z0-9 ]+) at (\d+) W \| ([0-9.]+) \[", sens, re.M)}
    f["sens_q3"] = {(arm(a), int(lim)): r for a, lim, r in re.findall(
        r"^\| ([a-z0-9 ]+) at (\d+) W against 420 W \| ([0-9.]+) \[", sens, re.M)}
    f["settling"] = [(int(b), int(lim), arm(a), int(n), cr, how, int(s)) for b, lim, a, n, cr, how, s in re.findall(
        r"^- block (\d+) at (\d+) W, ([a-z0-9 ]+): (\d+) attempt\(s\), crashes (.*?), (settled|stopped at its cap|ended) "
        r"after (\d+) s, ", des, re.M)]
    acc = des[des.index("Acceptance and tokens a step"):des.index("Crashes by limit, arm and class")]
    f["acc"] = {(int(lim), arm(a)): (x, y) for lim, a, x, y in re.findall(
        r"^\| (\d+) \| ([a-z0-9 ]+) \| ([0-9.]+|-) \| ([0-9.]+) \|$", acc, re.M)}
    cr = des[des.index("Crashes by limit, arm and class"):]
    f["crashes"] = re.findall(r"^- (.*)$", cr, re.M)
    f["xid"] = one(r"^Xid lines: (.*)$", cr).group(1)
    pre = part("## The predictions", "## Notes" if f["notes"] else None)
    f["predictions"] = {int(n): (v, d) for n, v, d in re.findall(r"^(\d)\. (hit|missed|not scored): (.*)$", pre, re.M)}
    return f


# ---- the registration and the run --------------------------------------------------------
def registration() -> str:
    """Phase K's section of PREREGISTRATION.md before its results, its addenda included."""
    text = (ROOT / "PREREGISTRATION.md").read_text(encoding="utf-8")
    m = re.search(r"^## Phase K:.*?(?=^## |\Z)", text, re.M | re.S)
    need(m is not None, "PREREGISTRATION.md has no Phase K section")
    s = m.group(0)
    i = s.find("\n" + RESULTS)
    return s if i < 0 else s[:i]


def reg_facts(reg: str) -> dict:
    """The registered figures and sentences the results quote."""
    j = joined(reg)

    def one(pat: str):
        m = re.search(pat, j)
        need(m is not None, f"the registration has no sentence matching {pat[:60]!r}")
        return m.groups()
    g: dict = {}
    g["cost"] = one(r"205 s, ([0-9.]+) h at the model's middle beta and ([0-9.]+) h at beta = 1, the pessimistic case; "
                    r"with every settling at its cap, ([0-9.]+) h at beta = 1")
    g["requests"] = one(r"\*\*Cost\.\*\* (\d+) blocks, (\d+) arm-runs, ([0-9,]+) requests, a warm-up arm-run, two floor "
                        r"windows and (\d+) settlings")
    g["l1"] = one(r"found that tg128 at 220 W kept ([0-9.]+) of its rate at 420 W")[0]
    g["m_power"] = one(r"the new file drew ([0-9.]+) W without speculation and ([0-9.]+), ([0-9.]+) and ([0-9.]+) W at "
                       r"depths 1, 2 and 3")
    g["tol"] = one(r"3\. Every window's two readings agree within the tolerance, ([0-9.]+) %\.")[0]
    g["none"] = "**Decision.** None. Later phases keep 420 W, stock clocks, the #33778 build, the new file and the " \
                "depth Phases M and I set" in j
    g["holds"] = "Depth 2 best on both the rate and the energy at every limit: the README says that depth 2 holds " \
                 "under these caps too." in j
    g["trade"] = "Running later phases at that limit would need a phase registered for it, since every comparison so " \
                 "far rests on 420 W." in j
    g["meter"] = "an external power meter, and so the sensor's own calibration" in j
    g["board"] = "The board's energy only. This phase reads nothing but the card" in j
    g["pilot_ratio"] = "so the pilot's ratio of the two readings is described and gates nothing" in j
    g["no_turn"] = "The model has no turn within these limits" in j
    return g


@functools.lru_cache(maxsize=None)
def run_facts(run: Path) -> dict:
    """The run's own files; read once for a run (the texts do not change what this returns)."""
    r: dict = {}
    env = (run / "env.txt").read_text(encoding="utf-8")
    m = re.search(r"^NVIDIA GeForce RTX 3090, ([0-9.]+), 420\.00 W$", env, re.M)
    need(m is not None, "env.txt does not give the card, its driver and 420 W")
    r["nvidia"] = m.group(1)
    r["start"] = datetime.fromisoformat(re.search(r"^date: (\S+)$", env, re.M).group(1))
    r["commit"] = re.search(r"^git: ([0-9a-f]{40}) 0 modified tracked files$", env, re.M).group(1)
    sched = KR.schedule()
    done = json.loads((run / KR.block_dir(sched[-1][0]) / "RUN_COMPLETE.json").read_text(encoding="utf-8"))
    r["end"] = datetime.strptime(done["completed_at"], "%Y-%m-%dT%H:%M:%S%z")
    r["rc"] = datetime.fromisoformat((run / "RUN_COMPLETE").read_text(encoding="utf-8").strip())
    r["driver"] = datetime.strptime(run.name.split("_", 1)[1], "%Y%m%d_%H%M%S")
    r["secs"] = int((r["end"] - r["start"]).total_seconds())
    need(r["driver"].date() == r["start"].date() and 0 < r["secs"] < 86400 and r["rc"] >= r["end"],
         "the blocks did not start on the driver's day and end within a day, before RUN_COMPLETE")
    r["blocks"], r["arms"], r["prompts"] = len(sched), len(ARMS), len(KR.H.prompt_meta()[0])
    ctl = (run / "k_control_check.txt").read_text(encoding="utf-8").split()
    need(ctl[0] == "pass" and ctl[7] == r["commit"], "the pilot's control is not a pass for the run's commit")
    r["pilot_commit"] = ctl[4]
    r["pilot"] = run.parent / "pilot" / Path(ctl[1]).name
    pc = json.loads((r["pilot"] / "k_control.json").read_text(encoding="utf-8"))
    need(pc["verdict"] == "pass" and pc["commit"] == r["pilot_commit"] and not pc["reasons"] and not pc["excepted"],
         "the pilot's control record is not the pass the check names")
    counts = pc["counts"]
    need(sorted(int(k) for k in counts) == sorted(LIMITS) and all(set(v) == set(ARMS) for v in counts.values()),
         "the pilot did not run the run's arms at the run's limits")
    need(all(not c["crashes"] for v in counts.values() for c in v.values()), "the pilot had a crash")
    r["pilot_requests"] = sum(c["answered"] for v in counts.values() for c in v.values())
    r["pilot_peak"] = max(c["peak_mib"] for v in counts.values() for c in v.values())
    mech = pc["mechanism"]
    need(mech["arm_runs"] == mech["windows"] == len(LIMITS) * len(ARMS) and mech["changes"] == mech["changes_agreed"]
         and mech["crashed_arm_runs"] == 0, "the pilot's mechanism is not the one described")
    r["pilot_changes"], r["pilot_windows"] = mech["changes"], mech["windows"]
    pr = [float(x) for x in pc["counter_over_field_pct"].values()]
    r["pilot_ratio"] = (f"{min(pr):.2f}", f"{max(pr):.2f}")
    for d in (run, r["pilot"]):
        need((d / "kernel.log").read_text(encoding="utf-8").strip() == "-- No entries --", f"{d.name}: an Xid line")
    off = (run / "offsets.txt").read_text(encoding="utf-8")
    m = re.search(r"checked before the change: .* read '(\d+) (\d+)'", off)
    need(m is not None, "the offsets were not read before the change")
    r["offsets"] = m.groups()
    need("read back '0 0'" in off, "the offsets were not read back as 0")
    r["max"] = re.search(r"graphics (\d+) MHz, memory (\d+) MHz", off).groups()
    need(f"bench/gpu_state.sh --expect-zeroed {r['max'][0]},{r['max'][1]} --limit {REF} passed" in off, "--expect-zeroed")
    need(f"read back '{r['offsets'][0]} {r['offsets'][1]}'" in off
         and f"bench/gpu_state.sh --expect --limit {REF} passed after the restore" in off, "the offsets were not restored")
    models = (run / "m_models_check.txt").read_text(encoding="utf-8")
    need(models.count("sha256 ok:") == 2 and "\nchecked: 2 files, 2 distinct, " in models,
         "the model check is not the one described")
    m = re.fullmatch(r"same: bench/prompts/h_prompts\.jsonl sha256 [0-9a-f]{64}, (\d+) prompts\n",
                     (run / "h_prompts_check.txt").read_text(encoding="utf-8"))
    need(m is not None and int(m.group(1)) == r["prompts"], "the prompt file was not checked as the registered one")
    need(re.fullmatch(r"\d+ files of 2 builds, 0 differences\n", (run / "h_builds_check.txt").read_text()) is not None,
         "the builds were not checked without a difference")
    for name in ("retries_1.txt", "retries_2.txt"):
        need((run / name).read_text(encoding="utf-8") == "", f"{name} is not empty")
    # the limit: each change the driver made, and the restore, as power.txt records them
    sets = [(x.split("\t")[1], int(re.search(r"set (\d+) W", x).group(1)), "read back after" in x)
            for x in (run / "power.txt").read_text(encoding="utf-8").splitlines() if "\tset " in x]
    want = []
    prev = REF
    for b, _, lim, _ in sched:
        if lim != prev:
            want.append((f"block{b}", lim, True))
        prev = lim
    need(sets == want + [("restore", REF, True)], "the limit's changes are not the schedule's, each read back, and "
                                                   "the restore")
    r["changes"] = len(want)
    after = (run / "gpu_state_after_restore.txt").read_text(encoding="utf-8")
    need(f"power_limit_w={REF}.00" in after and f"enforced_power_limit_w={REF}.00" in after,
         "the card did not end at 420 W")
    # every request: its attempts and the counted ones, as analysis/k_report.py reads them
    data = KR.load(run)
    tab = KR.G.table(data["attempts"], KR.ROUNDS)
    r["problems"] = len(data["problems"])
    r["attempts"], r["counted"], r["left_out"] = len(data["attempts"]), len(tab), KR.H.left_out(tab)
    r["first"] = sum(1 for a in data["attempts"] if a["round"] == "sq1" and a["attempt"] == 1 and a["ok"])
    # Phase H's prompts processed in part as 150 to 340 tokens at once, and the run's requests on them
    tags = set()
    for m in re.finditer(r"^\| (\S+) \| \d+ \| ([0-9, ]+) \|$", PIECES.read_text(encoding="utf-8"), re.M):
        if any(150 <= int(x) <= 340 for x in m.group(2).split(", ")):
            tags.add(m.group(1))
    r["piece_prompts"] = len(tags)
    r["piece_requests"] = sum(1 for a in tab.values() if a["tag"] in tags)
    return r


@functools.lru_cache(maxsize=None)
def other_phases() -> dict:
    """Phase M's and Phase I's requests counted and Phase J's, for the parts that list the phases at
    stock clocks: as analysis/j_results.py reads them."""
    mf, ifs = JRS.m_facts(), JRS.i_facts()
    j = JRS.run_facts(JRS.J_RUN)
    return {"m": mf, "i": ifs, "j_total": j["counted"], "j_piece": j["piece_requests"],
            "j_cell": sorted(j["piece"].values())[0]}


def stock_phases() -> list[str]:
    """The phases at stock clocks, in run order: every arm-run of the phase records both offsets read back as
    0 (maximum clocks 2,130 and 9,751 MHz), and every arm-run of the other llama-server phases records none."""
    later = sorted([*DS.LATER, "Q", "T"], key=lambda ph: DS.RUN_OF[ph].split("_", 1)[1])
    order = list(DS.PHASES) + later
    seen = {ph: {str(c["res"].get("offsets_zeroed")) for c in DS.cells(ph).values()} for ph in DS.PHASES}
    seen.update({ph: {str(r.get("offsets_zeroed")) for _, _, r in DS.later_records(ph)} for ph in later if ph != "T"})
    seen["S"] |= {str(r.get("offsets_zeroed")) for _, _, r in DS.run_records(DS.RUN_OF["S"])}  # its first run too
    need(all(v in ({"2130,9751"}, {"None"}) for v in seen.values()), f"an offsets record is mixed: {seen}")
    if second_host_at_stock():  # T's driver records no offsets_zeroed; its own record reads them as 0
        seen["T"] = {"2130,9751"}
    return [ph for ph in order if seen.get(ph) == {"2130,9751"}]


def second_host_at_stock() -> bool:
    """Phase T's driver never sets the offsets; its env.txt and gpu_state_after.txt read both as 0, through NVML."""
    run = DS.RES / DS.RUN_OF["T"]
    cards = [re.search(r"^card: (\{.*\})$", (run / "env.txt").read_text(encoding="utf-8"), re.M).group(1),
             (run / "gpu_state_after.txt").read_text(encoding="utf-8")]
    got = {(c["graphics_clock_offset"], c["memory_clock_offset"]) for c in map(json.loads, cards)}
    need(got == {(0, 0)}, f"the second host's offsets: {got}")
    return True


def latest_date() -> str:
    """The status line's date: the latest of the dates of PREREGISTRATION.md's results headings and of the days the
    phases' runs started (a phase whose results are its report alone has no heading)."""
    heads = re.findall(r"^### Phase [A-Z]\d? results, (\d{4}-\d\d-\d\d)$",
                       (ROOT / "PREREGISTRATION.md").read_text(encoding="utf-8"), re.M)
    need(bool(heads), "no results heading in PREREGISTRATION.md")
    days = [run.split("_")[1] for run in DS.RUN_OF.values()]
    return max(heads + [f"{d[:4]}-{d[4:6]}-{d[6:]}" for d in days])


# ---- the texts ---------------------------------------------------------------------------
def texts(run: Path, rep: str | None = None) -> dict[str, str]:
    """{where: text} for every part of the documents that states Phase K's results; `rep` stands
    in for the committed report's text (the tests' doctored reports)."""
    report = ROOT / "analysis" / f"k_report_{run.name}.md"
    need(report.is_file(), f"no committed report {report.name}")
    rep = report.read_text(encoding="utf-8") if rep is None else rep
    f, g, r, o = facts(rep), reg_facts(registration()), run_facts(run), other_phases()
    need(f["run"] == run.name, "the report is of another run")
    out: dict[str, str] = {}
    lv = f["levels"]
    q1, q3 = f["q1"], f["q3"]
    depths = (N1, N2, N3)
    pairs = tuple(K2.PAIRS)

    # ---- what every text leans on
    need(not f["gated"] and not f["notes"], "the report gives no verdicts, or notes something about the run")
    total = r["arms"] * r["blocks"] * r["prompts"]
    need(r["attempts"] == r["counted"] == r["first"] == total == int(g["requests"][2].replace(",", ""))
         and not r["left_out"] and not r["problems"], "not every request counted at its first attempt")
    need(int(g["requests"][0]) == r["blocks"] and int(g["requests"][1]) == r["blocks"] * r["arms"]
         and int(g["requests"][3]) == r["changes"], "the run's blocks and changes of the limit are not the registered")
    need(sorted(f["crash"]) == sorted((a, lim) for a in depths for lim in LIMITS)
         and set(f["crash"].values()) == {(0, 0, 0, "1.0000", "no")}, "an arm crashed, or fails the crash rule")
    need(f["crashes"] == ["none"] and f["xid"] == "0", "a crash or Xid line")
    need(r["piece_requests"] == r["piece_prompts"] * r["arms"] * r["blocks"], "a piece prompt's request is missing")
    need(len(q1) == len(pairs) * len(LIMITS) and len(q3) == len(ARMS) * len(CAPPED) and len(f["q2"]) == len(LIMITS),
         "the families' rows")
    need(g["tol"] == lv["tol"] and lv["passes"] == str(K2.PASSES), "the tolerance or the passes are not the registered")
    # the known negative
    kn = f["kn"]
    need(f["kn_state"] == (str(r["blocks"]), "1", "holds") and sorted(kn) == sorted(ARMS)
         and all(k["within"] == "yes" and float(lv["kn_lo"]) <= float(k["lo"]) and float(k["hi"]) <= float(lv["kn_hi"])
                 and k["n"] == r["prompts"] for k in kn.values()), "the known negative did not hold for every arm")
    # question 1, the rate: every depth faster than no speculation and than depth 1; depth 3 against
    # depth 2 not shown either way
    fast = [(a, c) for a, c in pairs if (a, c) != (N3, N2)]
    need(all(q1[(a, c, lim)]["v"] == FASTER and float(q1[(a, c, lim)]["lo"]) > 1 for a, c in fast for lim in LIMITS),
         "question 1: a depth not shown faster than no speculation or than depth 1 at a limit")
    need(all(q1[(N3, N2, lim)]["v"] == NOT and float(q1[(N3, N2, lim)]["lo"]) < 1 < float(q1[(N3, N2, lim)]["hi"])
             for lim in LIMITS), "question 1: depth 3 against depth 2 shown faster or slower at a limit")

    def both_below(x: dict) -> bool:
        return float(x["ec"][2]) < 1 and float(x["ef"][2]) < 1

    def both_span(x: dict) -> bool:
        return float(x["ec"][1]) < 1 < float(x["ec"][2]) and float(x["ef"][1]) < 1 < float(x["ef"][2])
    # question 1, the energy: every depth less than no speculation at every limit; depths 2 and 3 less
    # than depth 1 below 420 W and not shown at 420 W; depth 3 against depth 2 not shown below 420 W,
    # and at 420 W the two readings differ
    need(all(q1[(a, BASE, lim)]["ev"] == LESS and both_below(q1[(a, BASE, lim)]) for a in depths for lim in LIMITS),
         "question 1: a depth's energy per token not shown lower than no speculation's at a limit")
    need(all(q1[(a, N1, lim)]["ev"] == LESS and both_below(q1[(a, N1, lim)]) for a in (N2, N3) for lim in CAPPED)
         and all(q1[(a, N1, REF)]["ev"] == NOT and both_span(q1[(a, N1, REF)]) for a in (N2, N3)),
         "question 1: depth 2's or depth 3's energy against depth 1's is not lower below 420 W and not shown at 420 W")
    differ = "the readings differ (counter higher, field 186 not shown)"
    x32 = q1[(N3, N2, REF)]
    need(all(q1[(N3, N2, lim)]["ev"] == NOT and both_span(q1[(N3, N2, lim)]) for lim in CAPPED)
         and x32["ev"] == differ and float(x32["ec"][1]) > 1 and float(x32["ef"][1]) < 1 < float(x32["ef"][2]),
         "question 1: depth 3's energy against depth 2's is not as the text says")
    # question 2
    need(all(f["q2"][lim] == (NAME[N2], NAME[N2]) for lim in LIMITS), "question 2 does not give depth 2 on the rate "
                                                                       "and on the energy at every limit")
    # question 3: the rate lower from 280 W down for no speculation and depths 1 and 2, not shown at
    # 350 W; lower at every capped limit for depth 3; the energy lower from 280 W down for every arm,
    # at 350 W lower for depths 2 and 3 and not shown for no speculation and depth 1
    top, rest = CAPPED[0], CAPPED[1:]
    need(top == max(CAPPED), "the limits' order")
    need(all(q3[(a, lim)]["v"] == SLOWER and float(q3[(a, lim)]["hi"]) < 1 for a in ARMS for lim in rest)
         and all(q3[(a, top)]["v"] == NOT and float(q3[(a, top)]["lo"]) < 1 < float(q3[(a, top)]["hi"])
                 for a in (BASE, N1, N2))
         and q3[(N3, top)]["v"] == SLOWER and float(q3[(N3, top)]["hi"]) < 1,
         "question 3: the rates against 420 W are not as the text says")
    need(all(q3[(a, lim)]["ev"] == LESS and both_below(q3[(a, lim)]) for a in ARMS for lim in rest)
         and all(q3[(a, top)]["ev"] == LESS and both_below(q3[(a, top)]) for a in (N2, N3))
         and all(q3[(a, top)]["ev"] == NOT and both_span(q3[(a, top)]) for a in (BASE, N1)),
         "question 3: the energies against 420 W are not as the text says")
    # each arm slower and cheaper at each lower limit than at the one above, by estimate
    for a in ARMS:
        rates = [float(q3[(a, lim)]["rate"]) for lim in CAPPED]
        ens = [float(q3[(a, lim)]["ec"][0]) for lim in CAPPED]
        need(rates == sorted(rates, reverse=True) and ens == sorted(ens, reverse=True) and rates[0] < 1 and ens[0] < 1,
             "question 3: an arm's estimates do not fall with the limit")
    need(f["bends"] == {BASE: (f"{rest[0]} W", f"{LOW} W"), N1: (f"{rest[0]} W", f"{LOW} W"),
                        N2: (f"{rest[0]} W", f"{LOW} W"), N3: (f"{top} W", f"{LOW} W")},
         "the highest limit shown lower or the limit of least energy")
    need(f["trade"] == [(N2, top), (N3, top)]
         and all(float(q3[k]["lo"]) > K2.NEAR and q3[k]["ev"] == LESS for k in f["trade"]), "the trade-offs")
    holds = "depth 2 is the choice on both the rate and the energy per token at every limit: it holds under these " \
            "caps too."
    need(f["outcomes"] == [holds] + [f"A trade-off: {NAME[a]} at {lim} W has its energy per token shown lower than at "
                                     f"420 W with its rate not shown more than 2 % lower." for a, lim in f["trade"]],
         "the report's outcomes")
    need(g["none"] and g["holds"] and g["trade"] and g["meter"] and g["board"] and g["pilot_ratio"] and g["no_turn"],
         "the registration's sentences are not its own")
    # the readings: one window outside the tolerance, depth 1's at 350 W, which leaves its comparisons
    # three passes
    windows = sum(v[0] for v in f["readings"].values())
    need(windows == r["blocks"] * r["arms"] and f["nofig"] == 0 and f["outside_n"] == len(f["outside"]) == 1
         and sum(v[4] for v in f["readings"].values()) == 1, "the windows outside the tolerance are not one")
    ob, oa, olim, oc, of, oratio = f["outside"][0]
    need((oa, olim) == (N1, top) and float(oratio) > 1, "the window outside the tolerance is not depth 1's at 350 W, "
                                                         "its counter above its integral")
    three = {k for k, v in q1.items() if v["passes"] == 3} | {k for k, v in q3.items() if v["passes"] == 3}
    need(three == {(N1, BASE, top), (N2, N1, top), (N3, N1, top), (N1, top)}
         and all(v["passes"] in (3, 4) for v in [*q1.values(), *q3.values()]),
         "the comparisons with three passes are not depth 1's at 350 W")
    # the controls
    pairs_n = K2.PASSES * r["prompts"]
    need(sorted(f["text"]) == sorted((a, lim) for a in ARMS for lim in CAPPED)
         and set(f["text"].values()) == {(pairs_n, pairs_n)} and f["over"] == 0, "the controls")
    # the predictions
    p = f["predictions"]
    need(sorted(p) == [1, 2, 3, 4, 5, 6, 7], "the predictions")
    hits = [n for n in sorted(p) if p[n][0] == "hit"]
    need(hits == [1, 2, 5, 6, 7] and p[3][0] == p[4][0] == "missed", "the predictions scored")
    need(p[3][1] == f"{windows - 1} of {windows} windows within {lv['tol']} %", "prediction 3's count")
    m4 = re.fullmatch(r"(\d+) hit, 1 missed, 1 not scored: depth 2 against depth 1 at 420 W, energy not shown", p[4][1])
    need(m4 is not None, "prediction 4 missed other than on depth 2's energy against depth 1's at 420 W")
    hit4 = m4.group(1) if m4 else "0"
    need(all(re.fullmatch(r"\d+ hit, 0 missed, 0 not scored", p[n][1]) for n in (5, 6, 7)), "predictions 5 to 7")
    # the described
    need(sorted(f["energy"]) == sorted((lim, a) for lim in LIMITS for a in ARMS) == sorted(f["decode"])
         == sorted(f["acc"]), "the described tables' rows")
    need(len(f["settling"]) == r["changes"] and all(n == 1 and cr == "none" for *_, n, cr, _, _ in f["settling"]),
         "a settling crashed or started again")
    capped_s = [s for s in f["settling"] if s[5] == "stopped at its cap"]
    need(all(s[5] in ("settled", "stopped at its cap") for s in f["settling"]) and capped_s, "the settlings' ends")
    for a in depths:
        need(len({f["acc"][(lim, a)][0] for lim in LIMITS}) == 1, "an arm's acceptance differs between limits")
    dec = f["decode"]
    need(all(dec[(lim, a)]["sw"] == dec[(lim, a)]["hw"] == dec[(lim, a)]["brake"] == 0 for lim in LIMITS for a in ARMS),
         "a thermal or power-brake reason was set in a decode window")
    need(all(K2.NEAR * lim <= float(dec[(lim, a)]["w"]) <= lim for lim in CAPPED for a in ARMS),
         "a decode window's power above its limit, or more than 2 % below it")
    p420 = [dec[(REF, a)]["w"] for a in ARMS]
    need([float(x) for x in p420] == sorted(float(x) for x in p420), "the arms' power at 420 W does not rise with depth")
    sm_ref = [float(dec[(REF, a)]["sm"]) for a in ARMS]
    sm_low = [float(dec[(LOW, a)]["sm"]) for a in ARMS]
    need(max(sm_low) < min(sm_ref) and sm_low == sorted(sm_low, reverse=True),
         "the SM clock at 220 W is not below 420 W's, the lower the deeper the arm")
    need(float(q3[(BASE, LOW)]["rate"]) > float(g["l1"]), "no speculation at 220 W kept less of its rate than L1's tg128")
    need(float(f["floors"][0]) < 50 and float(f["floors"][1]) < 50, "a floor above 50 W")
    d1 = max(abs(float(f["sens_q1"][k]) - float(q1[k]["rate"])) for k in q1)
    d3 = max(abs(float(f["sens_q3"][k]) - float(q3[k]["rate"])) for k in q3)
    need(sorted(f["sens_q1"]) == sorted(q1) and sorted(f["sens_q3"]) == sorted(q3), "the sensitivity's rows")
    need(all((float(f["sens_q1"][k]) > 1) == (float(q1[k]["rate"]) > 1) for k in q1)
         and all(float(f["sens_q3"][k]) < 1 for k in q3), "a sensitivity estimate lies on the other side of 1")
    tm = r
    hours = f"{tm['secs'] / 3600:.1f}"
    need(float(g["cost"][0]) <= float(hours) <= float(g["cost"][2]), "the blocks' length is outside the Cost's range")

    def rates(a: str, c: str) -> str:
        return span([q1[(a, c, lim)]["rate"] for lim in LIMITS])

    def energies(a: str, c: str, lims=LIMITS, key: str = "ec") -> str:
        return span([q1[(a, c, lim)][key][0] for lim in lims])

    def ci(x: tuple) -> str:
        return f"{x[0]} ({x[1]} to {x[2]})"

    def q1_table() -> str:
        head = ["| comparison | rate | interval | rate verdict | energy, counter | energy, field 186 | passes | energy "
                "verdict |", "|---|---|---|---|---|---|---|---|"]
        rows = []
        for (a, c, lim), x in q1.items():       # in the report's order
            rows.append(f"| {NAME[a]} against {NAME[c]} at {lim} W | {x['rate']} | {x['lo']} to {x['hi']} | {x['v']} "
                            f"| {ci(x['ec'])} | {ci(x['ef'])} | {x['passes']} | {x['ev']} |")
        return "\n".join(head + rows)

    def q3_table() -> str:
        head = ["| comparison | rate | interval | rate verdict | energy, counter | energy, field 186 | passes | energy "
                "verdict |", "|---|---|---|---|---|---|---|---|"]
        rows = []
        for (a, lim), x in q3.items():          # in the report's order
            rows.append(f"| {NAME[a]} at {lim} W against 420 W | {x['rate']} | {x['lo']} to {x['hi']} | {x['v']} | "
                            f"{ci(x['ec'])} | {ci(x['ef'])} | {x['passes']} | {x['ev']} |")
        return "\n".join(head + rows)

    kn_table = "\n".join(["| arm | prompts | block 20 over block 1 | 90 % interval | within 0.99 to 1.01 |",
                          "|---|---|---|---|---|"]
                         + [f"| {NAME[a]} | {kn[a]['n']} | {kn[a]['ratio']} | {kn[a]['lo']} to {kn[a]['hi']} | "
                            f"{kn[a]['within']} |" for a in ARMS])
    pdesc = {1: "1. the known negative holds for every arm",
             2: "2. each arm's text at every limit below 420 W equals its text at 420 W in the same pass in at least "
                "98 % of its pairs",
             3: f"3. every window's two readings agree within {lv['tol']} %",
             4: "4. question 1's directions",
             5: "5. question 2 gives depth 2 on the rate and on the energy per token at every limit",
             6: "6. question 3's directions",
             7: "7. the highest limit with the rate shown lower is 350 W for depth 3; the limit of least energy per "
                "token is 220 W for every arm"}
    pres = {1: "hit", 2: f"hit: {pairs_n} of {pairs_n} pairs for every arm at every limit",
            3: f"missed: {p[3][1]}", 4: f"missed: {p[4][1]}", 5: f"hit: {p[5][1]}", 6: f"hit: {p[6][1]}",
            7: f"hit: {p[7][1]}"}
    pred_table = "\n".join(["| prediction | result |", "|---|---|"] + [f"| {pdesc[n]} | {pres[n]} |" for n in sorted(p)])
    en = f["energy"]
    caps_at_ref = [dec[(REF, a)]["cap"] for a in ARMS]
    rows_at_ref = [dec[(REF, a)]["rows"] for a in ARMS]
    limits_w = watts(LIMITS)
    low_rates = span([q3[(a, LOW)]["rate"] for a in ARMS])
    low_en = span([q3[(a, LOW)]["ec"][0] for a in ARMS])
    low_en_f = span([q3[(a, LOW)]["ef"][0] for a in ARMS])
    caveat = ("The energy figures are NVML's, the card's own counter and its power field, with no external meter: "
              "they are read as ratios between arms and limits within this run, and the joules are not calibrated.")
    scope = (f"One session, on this card with driver {tm['nvidia']}, at stock clocks, with 420 W the card's default limit; the board's energy "
             "alone, not the CPU's, the memory's or the host's.")

    # -- PREREGISTRATION.md, the results subsection
    res_parts = [
        RESULTS + DATE,
        para(f"Run `results/{run.name}`, on main at {tm['commit'][:7]}, after the load pilot "
             f"`results/pilot/{tm['pilot'].name}` on "
             + ("the same commit" if tm["pilot_commit"] == tm["commit"] else tm["pilot_commit"][:7])
             + ", which the driver's control accepted (`k_control_check.txt`).",
             f"The driver started at {tm['driver']:%H:%M} on {tm['driver']:%Y-%m-%d}; the blocks ran from "
             f"{tm['start']:%H:%M:%S} that day to {tm['end']:%H:%M:%S} on {tm['end']:%Y-%m-%d} ({tm['secs']:,} seconds, "
             f"or {hours} h, against the {g['cost'][0]} to {g['cost'][2]} h of \"Cost\"), and the driver wrote "
             f"`RUN_COMPLETE` at {tm['rc']:%H:%M:%S}.",
             f"Report: `analysis/{report.name}` (`analysis/k_report.py`, which reproduces it byte for byte from the "
             "run's directory).", "The run gives verdicts."),
        para(f"The load pilot passed its control (`k_control.json`): {tm['pilot_requests']} requests answered, two an "
             f"arm at each of the five limits, none crashed, the memory peaked at {tm['pilot_peak']:,} MiB, each of its "
             f"{tm['pilot_changes']} changes of the limit was read back, and its {tm['pilot_windows']} windows each had "
             "both marks.",
             f"Over its windows of a few seconds the counter read {tm['pilot_ratio'][0]} to {tm['pilot_ratio'][1]} % of "
             "the field-186 integral, described, gating nothing, as registered."),
        para("Before the blocks the driver hashed the new file's two splits against their registered sha256 "
             "(`m_models_check.txt`), found the prompt file the registered one (`h_prompts_check.txt`) and the builds "
             "without a difference from their record (`h_builds_check.txt`).",
             "The card ran at stock clocks throughout.",
             f"The driver read the offsets as {tm['offsets'][0]} and {tm['offsets'][1]}, set both to 0, read back 0 "
             f"and 0, recorded maximum clocks of {int(tm['max'][0]):,} and {int(tm['max'][1]):,} MHz and passed "
             f"`bench/gpu_state.sh --expect-zeroed {tm['max'][0]},{tm['max'][1]} --limit {REF}`; at the end it restored "
             f"+{tm['offsets'][0]} and +{tm['offsets'][1]}, read them back and passed `--expect --limit {REF}` "
             "(`offsets.txt`).",
             f"The power limit was changed {WORDS[tm['changes']]} times, before the blocks that begin at another "
             f"limit than the one before, each change read back, and was set to {REF} W and read back at the end "
             "(`power.txt`)."),
        para(f"**Requests and crashes.** {tm['counted']:,} of {total:,} requests counted: {WORDS[r['arms']]} arms, "
             f"{WORDS[r['blocks']]} blocks, {r['prompts']} prompts.",
             "Every one counted at its first attempt, so both retry rounds had nothing to send, and no prompt was "
             "left out by the 32-token or ending rule.",
             "No server crashed and nothing hung, in the blocks or while the card settled: no P, D or O crash in "
             "any arm at any limit, and `kernel.log` holds no Xid line (\"-- No entries --\").",
             f"The crash rule finds none of the {WORDS[len(depths)]} MTP arms failing at any of the "
             f"{WORDS[len(LIMITS)]} limits (each 0 own crashes against no speculation's 0)."),
        para(f"**Known negative.** It holds: each arm's rate in block {r['blocks']} over its rate in block 1, both at "
             f"{REF} W, per prompt, with its {lv['kn']} % interval within {lv['kn_lo']} to {lv['kn_hi']}:"),
        kn_table,
        para("So question 3 gives verdicts.",
             "The two ends' energy per token, described and gating nothing: the last block's window over the "
             f"first's was {span([f['ends'][a]['counter'] for a in ARMS])} by the counter and "
             f"{span([f['ends'][a]['field'] for a in ARMS])} by field 186 across the four arms."),
        para(f"**Question 1** (each pair at each limit; {lv['q1']} % intervals; the rate over prompts and passes, the "
             "energy per token over passes, from the counter and from the field-186 integral, a verdict on energy "
             "standing only when both readings give it):"),
        q1_table(),
        para(f"On the rate, every depth was faster than no speculation at every limit: depth 1 at {rates(N1, BASE)} "
             f"of its rate, depth 2 at {rates(N2, BASE)} and depth 3 at {rates(N3, BASE)}.",
             f"Depths 2 and 3 were faster than depth 1 at every limit, at {rates(N2, N1)} and {rates(N3, N1)}.",
             f"Depth 3 against depth 2 was not shown faster or slower at any limit ({rates(N3, N2)})."),
        para("On the energy per token, every depth took less than no speculation at every limit: by the counter, "
             f"depth 1 {energies(N1, BASE)} of it, depth 2 {energies(N2, BASE)} and depth 3 {energies(N3, BASE)}.",
             f"Depths 2 and 3 took less than depth 1 at every limit below {REF} W ({energies(N2, N1, CAPPED)} and "
             f"{energies(N3, N1, CAPPED)}); at {REF} W neither was shown either way "
             f"({q1[(N2, N1, REF)]['ec'][0]} and {q1[(N3, N1, REF)]['ec'][0]}).",
             f"Depth 3 against depth 2 was not shown either way below {REF} W ({energies(N3, N2, CAPPED)}); at {REF} W "
             f"the two readings differ, the counter's interval above 1, {x32['ec'][1]} to {x32['ec'][2]} around "
             f"{x32['ec'][0]}, and the integral's across it, {x32['ef'][1]} to {x32['ef'][2]} around {x32['ef'][0]}, "
             "so there is no verdict."),
        para(f"**Question 2.** Phase A's rule gives depth 2 on the rate and on the energy per token at each of the "
             f"{WORDS[len(LIMITS)]} limits, from each reading."),
        para(f"**Question 3** (each arm at each limit below {REF} W against itself at {REF} W in the same pass; "
             f"{lv['q3']} % intervals):"),
        q3_table(),
        para(f"On the rate, no speculation and depths 1 and 2 were shown slower than at {REF} W at "
             f"{watts(rest)}, and not shown either way at {top} W; depth 3 was shown slower at every limit below "
             f"{REF} W.",
             f"So the highest limit at which the rate is shown lower is {rest[0]} W for no speculation and depths 1 "
             f"and 2, and {top} W for depth 3; as registered, the arms are not compared on it, since it depends on "
             "each arm's precision.",
             f"At {LOW} W the arms kept {low_rates} of their rate at {REF} W."),
        para(f"On the energy per token, every arm took less than at {REF} W at {watts(rest)}; at {top} W depths 2 "
             f"and 3 took less ({q3[(N2, top)]['ec'][0]} and {q3[(N3, top)]['ec'][0]} by the counter), and no "
             "speculation and depth 1 were not shown either way.",
             f"At {LOW} W the arms took {low_en} of their energy per token at {REF} W by the counter and {low_en_f} "
             "by field 186.",
             f"The limit of least energy per token, by Phase A's rule over the limits, is {LOW} W for every arm, "
             "the lowest limit run, from each reading."),
        para(f"**What follows.** No decision follows from this phase: later phases keep {REF} W, stock clocks, the "
             "#33778 build, the new file and the depth Phases M and I set.",
             "Of the outcomes \"Decision\" lists, two apply.",
             "Depth 2 is the choice on both the rate and the energy per token at every limit, so depth 2 holds "
             "under these caps too.",
             f"And there is a trade-off at {top} W for {listed([NAME[a] for a, _ in f['trade']])}: the energy per "
             f"token shown lower than at {REF} W while the rate is not shown more than 2 % lower, its lower bound at "
             f"question 3's level above 0.98 ({listed([q3[k]['lo'] for k in f['trade']])}).",
             "Running later phases at that limit would need a phase registered for it, since every comparison so "
             f"far rests on {REF} W.",
             "No arm fails the crash rule, the known negative holds, and question 2 is decided at every limit."),
        para(f"**The readings.** {windows - 1} of the {windows} windows have their counter within {lv['tol']} % of "
             "their field-186 integral.",
             f"One does not: {NAME[oa]} at {olim} W in block {int(ob[1:])}, counter {oc} J against {of} J, a ratio "
             f"of {oratio}.",
             "Its energy figure is left out, so the three comparisons of depth 1 at that limit in question 1 and "
             "depth 1's in question 3 rest on three passes, the fewest a comparison is judged on.",
             "No limit has windows outside the tolerance in more than one pass, so the registered revision with an "
             "external meter is not called for.",
             "By limit and arm, the mean difference of the counter from the integral ran from "
             f"{min((v[1] for v in f['readings'].values()), key=float)} to "
             f"{max((v[1] for v in f['readings'].values()), key=float)} %."),
        para(f"**Controls, described.** Each arm's text at every limit below {REF} W was its text at {REF} W in the "
             f"same pass in all {pairs_n} (prompt, pass) pairs.",
             "No capped window's mean field-186 power lay above its limit."),
        "**Predictions.**",
        pred_table,
        para(f"Prediction 3 missed on the one window outside the tolerance, by {oratio} against a bound of "
             f"{1 + float(lv['tol']) / 100:.4f}.",
             f"Prediction 4 missed on one of its directions: depth 2 was predicted to take less energy per token than "
             f"depth 1 at {REF} W, and that was not shown ({q1[(N2, N1, REF)]['ec'][0]} by the counter, "
             f"{q1[(N2, N1, REF)]['ec'][1]} to {q1[(N2, N1, REF)]['ec'][2]}); {hit4} of its directions hit, and "
             "one, depth 3 taking more "
             f"than depth 2 at {REF} W, is not scored, the readings differing there.",
             f"Predictions {listed([str(n) for n in hits])} hit.",
             "The model had put every arm's least energy at the lowest limit, and that is what the run gives; it "
             "says nothing about limits below 220 W."),
        para("**Described, not judged.** " + caveat,
             f"By the counter, no speculation took {en[(REF, BASE)][0]} J a token at {REF} W and "
             f"{en[(LOW, BASE)][0]} at {LOW} W, and depth 2 {en[(REF, N2)][0]} and {en[(LOW, N2)][0]}.",
             f"The floor, field 186's mean over 30 s at P8 with no server, was {f['floors'][0]} W before the warm-up "
             f"and {f['floors'][1]} W after the last block.",
             "The report gives every energy figure beside itself less "
             "the floor times its span, and each request's decode window as read and with its ends moved half a second "
             "either way.",
             f"In the requests' decode windows the card drew {listed(p420)} W at {REF} W for no speculation and "
             f"depths 1, 2 and 3, against Phase M's {listed(list(g['m_power']))}, with the power-cap reason set in "
             f"{min(caps_at_ref)} to {max(caps_at_ref)} of an arm's {min(rows_at_ref):,} to {max(rows_at_ref):,} "
             "one-second samples; under each lower limit every arm drew within 2 % of the limit, "
             + listed([span([dec[(lim, a)]["w"] for a in ARMS]) + f" W at {lim}" for lim in CAPPED]) + ".",
             f"The mean SM clock was {span([dec[(REF, a)]['sm'] for a in ARMS])} MHz at {REF} W and "
             f"{span([dec[(LOW, a)]['sm'] for a in ARMS])} MHz at {LOW} W, the lower the deeper the arm; the mean "
             f"temperature {span([dec[(REF, a)]['c'] for a in ARMS])} C at {REF} W and "
             f"{span([dec[(LOW, a)]['c'] for a in ARMS])} C at {LOW} W; no thermal or power-brake reason was set.",
             "Each depth's share of drafted tokens accepted was the same at every limit: "
             + listed([f"{f['acc'][(REF, a)][0]} at {NAME[a]}" for a in depths]) + ".",
             f"Of the {WORDS[len(f['settling'])]} settlings after a change of the limit, {WORDS[len(capped_s)]} "
             "stopped at their cap and the others settled by the rule; none crashed.",
             f"Without each block's first arm-run every pair of question 1 keeps two passes of four; the rate "
             f"estimates moved by at most {d1:.4f} in question 1 and {d3:.4f} in question 3, and with two passes "
             "the energy intervals say nothing.",
             f"Without speculation the rate at {LOW} W was {q3[(BASE, LOW)]['rate']} of its rate at {REF} W; L1's "
             f"llama-bench, on the old file with the clock offsets, had kept {g['l1']}: another tool and another "
             "session, not a comparison this phase makes."),
        para("**Limits.** " + scope,
             "The sensor's calibration is not checked, as \"Not in this phase\" says.",
             "Energy per token is read per window, so an energy comparison has three degrees of freedom or two.",
             f"Nothing ran below {LOW} W or above {REF} W, with thinking off, with requests in flight, on long "
             "prompts or on the old file."),
    ]
    out["PREREGISTRATION.md, the results"] = "\n\n".join(res_parts)

    # -- the README's Phase K section
    def cell(x: dict) -> str:
        return f"{x['rate']}, {x['ec'][0]}"
    t1 = "\n".join(
        ["| limit | depth 1, rate and energy | depth 2, rate and energy | depth 3, rate and energy |", "|---|---|---|---|"]
        + [f"| {lim} W | " + " | ".join(cell(q1[(a, BASE, lim)]) for a in depths) + " |" for lim in LIMITS])
    t2 = "\n".join(
        ["| limit | no speculation, rate and energy | depth 1, rate and energy | depth 2, rate and energy | depth 3, "
         "rate and energy |", "|---|---|---|---|---|"]
        + [f"| {lim} W | " + " | ".join(cell(q3[(a, lim)]) for a in ARMS) + " |" for lim in CAPPED])
    ke = DS.k_energy()
    need(ke["pick"] == {"counter": N1, "field": N1} and all(v < 1 / K2.NEAR for v in ke["lo"].values())
         and ke["counter_rank"] in (2, 3) and ke["field_rank"] == 1 and ke["same"] and ke["move"] < 0.001
         and (ke["arm"], ke["limit"]) == (oa, olim),
         "question 2 corrected over the limits, or the window left out, is not as the text says")
    sec = [
        README_HEADING,
        para(f"Every phase before this one ran at the card's default power limit, {REF} W, but for L1's power "
             "block.",
             f"Phase K ran no speculation and MTP at depths 1, 2 and 3, on the new file and the #33778 build, at "
             f"limits of {limits_w}: Phase H's 100 prompts, one request at a time, thinking on, responses of up to "
             f"512 tokens, in {WORDS[r['blocks']]} blocks, four at each limit.",
             "It read the decode rate and the board's energy per generated token, from NVML's energy counter and "
             "from the integral of its power field; a verdict on energy needed both readings to agree, and a window "
             f"where they differed by more than {lv['tol']} % was left out.",
             "It ran at stock clocks.", "It was registered to change no setting."),
        para(f"Against no speculation at the same limit (the rate ratio, then the energy per token ratio by the "
             f"counter; {lv['q1']} % intervals in the report):"),
        t1,
        para(f"All {total:,} requests counted, and none crashed.",
             f"Each arm's rate in the last block against the first, both at {REF} W, stayed within 1 %, each "
             f"{lv['kn']} % interval within {lv['kn_lo']} to {lv['kn_hi']} (estimates "
             f"{span([kn[a]['ratio'] for a in ARMS])}), so the known negative held.",
             "At every limit every depth was faster than no speculation and took less energy per token, depths 2 "
             "and 3 were faster than depth 1, and depth 3 against depth 2 was not shown faster or slower.",
             f"Depths 2 and 3 took less energy per token than depth 1 at every limit below {REF} W; at {REF} W that "
             "was not shown.",
             f"Depth 3 against depth 2 on energy was not shown either way below {REF} W, and at {REF} W the two "
             "readings disagreed, so there is no verdict.",
             f"The rule fixed before the run (question 2, one-sided {lv['q2']} % at each limit, not corrected over "
             "the limits) gave depth 2 on the rate and on the energy per token at every limit: depth 2 holds under "
             "these caps too.",
             f"Corrected over the {WORDS[len(LIMITS)]} limits, depth 1 would not be shown to take more than 2 % more "
             f"energy per token than depth 2 at {REF} W, and the rule would give depth 1 there."),
        para(f"Each arm against itself at {REF} W in the same pass (the rate ratio, then the energy per token ratio "
             f"by the counter; {lv['q3']} % intervals in the report):"),
        t2,
        para(f"The rate was shown lower than at {REF} W from {rest[0]} W down without speculation and at depths 1 "
             f"and 2, and from {top} W down at depth 3.",
             f"Energy per token was shown lower from {rest[0]} W down for every arm, and already at {top} W for depths "
             "2 and 3, where the rate fell by less than 2 %.",
             f"The lowest limit run, {LOW} W, took the least energy per token for every arm.",
             f"No decision follows: later phases on the first host keep {REF} W, and running them there at a lower "
             "limit would need a phase registered for it."),
        para(caveat, scope,
             f"One of the {windows} windows, {NAME[oa]} at {olim} W in one pass, had its counter {oratio} of its "
             f"integral and was left out, so that arm's comparisons at {olim} W rest on three passes.",
             f"Its counter reading was one of the middle two of that arm's {WORDS[ke['passes']]} at {olim} W and its "
             f"field-186 reading the lowest; kept, it would move the {WORDS[ke['n']]} counter estimates it enters by "
             f"at most {ke['move']:.4f}, and no verdict would change.",
             f"Described, not judged: in decode windows the card drew {listed(p420)} W at {REF} W for no "
             f"speculation and depths 1, 2 and 3, and within 2 % of each lower limit; its mean SM clock was "
             f"{span([dec[(REF, a)]['sm'] for a in ARMS])} MHz at {REF} W and "
             f"{span([dec[(LOW, a)]['sm'] for a in ARMS])} MHz at {LOW} W; each arm's text at a lower limit was its "
             f"text at {REF} W in every pair; and the share of drafted tokens accepted did not change with the limit."),
        para(f"Predictions {listed([str(n) for n in hits])} held.",
             f"Prediction 3 missed on the one window outside {lv['tol']} %, and prediction 4 on one direction of "
             f"{int(hit4) + 2}: depth 2 was predicted to take less energy per token than depth 1 at {REF} W, "
             f"which was not shown; {hit4} hit, and one, depth 3 against depth 2 at {REF} W, was not scored, the "
             "readings differing there."),
        para("These rates were measured at stock clocks, so they are not comparable with Phases A to F.",
             f"[Verdicts and caveats](PREREGISTRATION.md#phase-k-results-{DATE}),",
             f"[report](analysis/{report.name}),", f"[raw data](results/{run.name})."),
    ]
    out["docs/phases/k.md, the Phase K section"] = "\n\n".join(sec)

    # -- the README's other parts that name Phase K
    stock = stock_phases()
    need(STOCK == listed(stock), f"the phases at stock clocks are {stock}")
    on_host = listed([p for p in stock if p != "T"])  # those on this study's host, whose card alone is overclocked
    lt = DS.later()
    need(all(lt[ph]["crashed"] == 0 and lt[ph]["ub"] == 0 for ph in DS.LATER), "a crash or an `-ub` in N, P, R, S or V")
    first = DS.s_first()
    need(first["crashed"] == first["ub"] == 0 and first["requests"] == lt["S"]["requests"] == 9600
         and first["flight_mtp"] == lt["S"]["flight_mtp"] == 4800, "Phase S's two runs are not as the texts say")
    sn = first["requests"] + lt["S"]["requests"]
    nn, pn, rn = lt["N"]["requests"], lt["P"]["requests"], lt["R"]["requests"]
    DS.q_facts()                      # Phase Q's run is what the sentences below say of it, its build among them
    qn = sum(len(r["rows"]) for _, _, r in DS.later_records("Q"))
    flight, rflight = lt["P"]["flight_mtp"], lt["R"]["flight_mtp"]
    vn, vflight = lt["V"]["requests"], lt["V"]["flight_mtp"]
    need(set(lt["P"]["flight_depths"]) == {"2"} and set(lt["R"]["flight_depths"]) == {"1", "2"}
         and set(lt["V"]["flight_depths"]) == {"1", "2", "3"},
         "the depths of the MTP requests in flight of Phase P, R or V")
    tn = sum(len(r["rows"]) for _, _, r in DS.run_records(DS.RUN_OF["T"]))
    t_off = {r["arm"] for _, _, r in DS.run_records(DS.RUN_OF["T"]) if r["think"] is False}
    need(all(any("/4897f076/" in a for a in r["argv"]) for _, _, r in DS.run_records(DS.RUN_OF["T"])),
         "Phase T's build")
    need(not any(r.get("crashed") or r.get("left_for_retry") or r.get("unanswered") or "-ub" in r["argv"]
                 or "--ubatch-size" in r["argv"] for _, _, r in DS.run_records(DS.RUN_OF["T"])),
         "a crash or an `-ub` in Phase T")
    by = DS.server_builds()
    need(by["N"] == by["P"] == by["R"] == by["S"] == by["V"] == {"4897f0762"}
         and all(by[ph] <= {"base", "pr33778"} for ph in DS.PHASES)
         and [ph for ph in DS.PHASES if "pr33778" in by[ph]][0] == "H", "the builds the status names")
    out["docs/findings.md, the clocks"] = para(
        "**Phases L1 to F ran with the card overclocked.** A service on the first host adds 100 MHz to the graphics "
        "clock and 800 MT/s to the memory transfer rate at every boot.",
        f"Phases {STOCK} and the zeroed half of one diagnostic replay, in [the crashes](#the-crashes), ran with "
        "both offsets at 0, the card's stock clocks.",
        f"Compare the numbers of Phases L1 to F with each other, not with those of Phases {STOCK} or with a "
        "card at stock clocks "
        "([erratum](PREREGISTRATION.md#erratum-the-card-ran-with-clock-offsets-in-every-phase-2026-12-05)).")
    out["docs/findings.md, the status"] = para(
        f"**Status, {latest_date()}:** phases L1 to L3, A, its replication A2, B, D, E, F, G, H, M, I, J, K, N, P, Q, "
        "R, S, T and V have run.",
        f"Phases {STOCK} ran at stock clocks.",
        "Phases N, P, Q, R, S, T and V ran on upstream llama.cpp 4897f0762, the others on a274a3948, from Phase H also with "
        "#33778.")
    out["docs/findings.md, what it found"] = para(
        f"**Under power limits from {REF} down to {LOW} W depth 2 stayed the choice; from {rest[0]} W down every arm "
        "ran slower and took less board energy per token.**",
        f"At {limits_w}, on Phase H's prompts with the new file, every MTP depth was faster than no speculation and "
        "took less board energy per generated token.",
        "The rule fixed before the run chose depth 2 by rate and by energy at every limit; by energy at "
        f"{REF} W, only without correcting for the {WORDS[len(LIMITS)]} limits.",
        "The energy is NVML's reading of the board alone, with no external meter, in one session; no setting "
        f"changes. Measured at stock clocks. [K]({ANCHOR})", initial="- ", indent="  ")
    mf, ifs = o["m"], o["i"]
    out["docs/findings.md, the crashes in what it found"] = para(
        "**In the llama-server phases up to F, all run with the card overclocked, 18 to 36 % of runs crashed; at stock "
        f"clocks a replay and Phases {STOCK} produced no crash.**",
        "Each crash came with an Xid 109 while a prompt was being processed, the signature of a GPU hang that a "
        "replay of prompts alone reproduced, and the server exited.",
        "In a later replay, 44 of 821 prompt requests crashed with the clock offsets and none of 9,147 with both "
        "offsets at 0, although the card ran hotter without them.",
        f"Phases {STOCK}, at stock clocks, had no crash in 576, 3,600, {mf['total']:,}, {ifs['total']:,}, "
        f"{o['j_total']}, {total:,}, {nn:,}, {pn:,}, {qn:,}, {rn:,}, {sn:,} (over S's two runs), {tn:,} and {vn:,} "
        "requests. "
        "[Crashes](#the-crashes)",
        initial="- ", indent="  ")
    out["docs/phases/README.md, the row of phases"] = (
        f"| [K]({ANCHOR}) | How do the decode rate and the board's energy per token change with the power limit, "
        f"and does depth 2 hold under a cap? | Depth 2 holds at all {WORDS[len(LIMITS)]} limits, {REF} to {LOW} W; "
        f"at {REF} W its energy advantage over depth 1 holds only without correcting for the {WORDS[len(LIMITS)]} "
        f"limits. At {LOW} W the arms kept {low_rates} of "
        f"their rate at {REF} W and took {low_en} of their energy per token (NVML's readings, ratios only). No "
        "setting changes. |")
    pdoc, plv, _ = o["j_cell"]
    out["docs/crashes.md, the crashes"] = para(
        "Phase H, also at stock clocks and the default `-ub`, had no crash in 3,600 requests on short prompts, 612 "
        "of them on the 17 prompts processed in part as 150 to 340 tokens at once; it ran no arm with the offsets "
        "either.",
        f"Phase M, on the same prompts, at stock clocks and the default `-ub`, had no crash in {mf['total']:,} "
        f"requests, {mf['piece_requests']:,} of them on those {mf['piece_prompts']} prompts, and ran no arm with "
        "the offsets.",
        f"Phase I, on the same prompts with responses of up to 2,048 tokens, at stock clocks and the default `-ub`, "
        f"had no crash in {ifs['total']:,} requests, {ifs['piece_requests']:,} of them on those "
        f"{ifs['piece_prompts']} prompts, and ran no arm with the offsets.",
        f"Phase J, on Phase G's documents at 65,536 and 113,664 tokens, at stock clocks and the default `-ub`, had "
        f"no crash in {o['j_total']} requests, {o['j_piece']} of them on {pdoc} at {plv:,}, the one prompt "
        "processed in part as 150 to 340 tokens at once, and ran no arm with the offsets.",
        f"Phase K, on Phase H's prompts at power limits of {REF} to {LOW} W, at stock clocks and the default `-ub`, "
        f"had no crash in {total:,} requests, {tm['piece_requests']:,} of them on Phase H's {tm['piece_prompts']} "
        "prompts with such a piece, and ran no arm with the offsets.",
        f"Phases N, P, Q and R, on Phase H's prompts on upstream 4897f0762, at stock clocks and the default `-ub`, had "
        f"no crash in {nn:,}, {pn:,}, {qn:,} and {rn:,} requests and ran no arm with the offsets. Of these, {flight:,} "
        f"of Phase P's ran MTP at depth 2 with two or four requests in flight, and {rflight:,} of Phase R's ran MTP at "
        "depth 1 or 2 with two or four.",
        f"Phase S, on 100 other prompts on the same build and settings, had no crash in {lt['S']['requests']:,} "
        f"requests in either of its two runs, {lt['S']['flight_mtp']:,} of each with MTP at depth 1, 2 or 3 in two or "
        "four requests in flight, and ran no arm with the offsets.",
        f"Phase T, on Phase S's prompts on a second host, with both offsets 0 and the default `-ub`, had no crash in "
        f"{tn:,} requests and ran no arm with the offsets.",
        f"Phase V, on 100 more prompts on the same build, with both offsets 0 and the default `-ub`, had no crash in "
        f"{vn:,} requests, {vflight:,} of them with MTP at depth 1, 2 or 3 in two or four requests in flight, and ran "
        "no arm with the offsets.",
        "On upstream 4897f0762, which prompts were processed in part as 150 to 340 tokens at once was not "
        "counted.")
    out["docs/limitations.md, not covered: clocks"] = para(
        f"Two RTX 3090 cards, each in its own host: the first, overclocked as [the findings](docs/findings.md) describe "
        f"in every phase it ran but {on_host}; the second, at stock clocks, in Phase T alone.",
        initial="- ", indent="  ")
    out["docs/limitations.md, not covered: energy"] = para(
        "Energy only in Phase K, and only the board's: read from NVML's counter and power field with no external "
        "meter, so its figures are ratios within one session, not calibrated joules, and the CPU, the memory and "
        f"the rest of the host are not in them. A ratio across limits rests on the counter's error not changing "
        f"with the limit, which nothing here tests. No limit below {LOW} W was run.", initial="- ", indent="  ")
    out["docs/limitations.md, not covered: prompts"] = para(
        "MT-Bench's 40 first turns, short English prompts, in Phases A and D to F, eight documents with one question "
        "each in Phases G and J, 100 prompts from dolly, GSM8K and HumanEval in Phases H, M, I, K, N, P, Q and R, and "
        "100 others from the same three sources in Phases S and T and 100 more in Phase V; "
        "responses up to 512 tokens, and up to 2,048 in Phases I, N, P, Q, R, S, T and V; thinking on, but off in Phase D2, in "
        f"{WORDS[len(lt['P']['think_off'])]} of Phase P's arms, in {WORDS[len(lt['R']['think_off'])]} of Phase R's, "
        f"in {WORDS[len(lt['S']['think_off'])]} of Phase S's, in {WORDS[len(t_off)]} of Phase T's and in "
        f"{WORDS[len(lt['V']['think_off'])]} of Phase V's; greedy decoding, Phase Q's apart.",
        initial="- ", indent="  ")
    out["docs/host.md, the GPU row"] = (
        f"| GPU | RTX 3090 24 GB, driver 610.43.02, power limit {REF} W (the card's default), which L1's power block "
        f"and Phase K lowered to as little as {LOW} W; +100 MHz graphics and +800 MT/s memory offsets in every phase "
        f"on the first host but {on_host}, which ran at stock clocks |")

    # -- docs/xid_findings.md
    out["docs/xid_findings.md, Phase K"] = para(
        f"Phase K, at stock clocks and the default `-ub`, on the #33778 build with the new file and Phase H's "
        f"prompts, at power limits of {limits_w}, had no crash in its load pilot ({tm['pilot_requests']} requests) or "
        f"its run ({total:,} requests, and those sent while the card settled after each change of the limit), and "
        f"the kernel logs of both hold no Xid line (PREREGISTRATION.md, \"Phase K results, {DATE}\").",
        f"The {tm['piece_prompts']} prompts processed in a piece of 150 to 340 tokens had "
        f"{tm['piece_requests']:,} requests in the run, all answered.")
    prereg = (ROOT / "PREREGISTRATION.md").read_text(encoding="utf-8")
    heads = {ph: re.findall(rf"^### Phase {ph} results, (\d{{4}}-\d\d-\d\d)$", prereg, re.M) for ph in ("N", "P")}
    need(all(len(v) == 1 for v in heads.values()), "Phase N's or P's results heading")
    logs = {ph: (DS.RES / DS.LATER[ph] / "kernel.log").read_text(encoding="utf-8") for ph in ("N", "P")}
    need(all(x.strip() == "-- No entries --" for x in logs.values()), "a kernel log of Phase N or P holds entries")
    out["docs/xid_findings.md, Phases N and P"] = para(
        f"Phases N and P, at stock clocks and the default `-ub`, on upstream 4897f0762 with Phase H's prompts, had no "
        f"crash in their runs ({nn:,} and {pn:,} requests), Phase P's {flight:,} of them with MTP at depth 2 and two "
        "or four requests in flight, and the kernel logs of both runs hold no Xid line (PREREGISTRATION.md, "
        f"\"Phase N results, {heads['N'][0]}\" and \"Phase P results, {heads['P'][0]}\").")
    return LY.place(out)


def main(argv: list[str]) -> int:
    if len(argv) != 1:
        raise SystemExit("usage: k_results.py results/k1_<stamp>")
    run = Path(argv[0])
    run = run if run.is_absolute() else ROOT / run
    for name, text in texts(run).items():
        print(f"<!-- {name} -->\n{text}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
