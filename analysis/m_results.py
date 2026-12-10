"""Phase M's results as the documents state them.

Prints PREREGISTRATION.md's "### Phase M results" subsection, the README's
Phase M section and every other README part that names Phase M, and
docs/xid_findings.md's Phase M paragraph, from three sources: the run's
committed report (analysis/m_report_<run>.md, which analysis/m_report.py
reproduces byte for byte from the run's directory), the run's own files, and
Phase M's registration (its section of PREREGISTRATION.md before the results).
Every figure comes from them, and so does every direction and verdict word:
where a sentence's shape assumes a direction, an order or a verdict, the script
checks the figures against it and stops when they do not fit, rather than print
a sentence the data do not support.

tests/test_m_predictions.py holds each committed text to this output byte for
byte.

    python3 analysis/m_results.py results/m1_20261210_164550
"""
from __future__ import annotations

import json
import re
import sys
import textwrap
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATE = "2026-12-11"
RESULTS = "### Phase M results, "
README_HEADING = "### M: the MTP head of 2026-12-07"
ANCHOR = "#m-the-mtp-head-of-2026-12-07"
PIECES = ROOT / "analysis" / "h_prompts_pieces.md"
RECORD = ROOT / "docs" / "weights" / "UD-IQ4_XS-mtp1207.mtp_verify.json"
DECIMAL = re.compile(r"(?<![\w.])\d+\.\d+(?!\w|\.\w)")
WORDS = {2: "two", 3: "three", 5: "five", 8: "eight", 10: "ten"}
KIND = {"code": "code", "math": "maths", "brainstorming": "brainstorming", "creative_writing": "creative writing",
        "general_qa": "general questions"}


def need(ok: bool, why: str) -> None:
    """The words printed assume this; when the figures do not fit them, stop."""
    if not ok:
        raise SystemExit(f"m_results: the text does not fit the data: {why}")


def joined(text: str) -> str:
    return " ".join(text.split())


def para(*sentences: str, initial: str = "", indent: str = "") -> str:
    """Sentences joined and wrapped at 78 columns; no line may start what Markdown reads as a list,
    heading, table row or quote."""
    text = textwrap.fill(" ".join(sentences), 78, initial_indent=initial, subsequent_indent=indent,
                         break_long_words=False, break_on_hyphens=False)
    for line in text.split("\n")[1:]:
        s = line[len(indent):]
        need(not re.match(r"(- |\* |\+ |\d+[.)] |#{1,6} |\||>)", s), f"a wrapped line reads as Markdown: {s[:30]!r}")
    return text


def listed(xs: list[str]) -> str:
    """'a', 'a and b', 'a, b and c'."""
    return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]


def sign(x: str) -> float:
    return float(x)


# ---- the report -----------------------------------------------------------------------
def facts(rep: str) -> dict:
    """The figures the documents quote, as the report prints them."""
    f: dict = {}

    def one(pat: str, text: str = rep, flags: int = re.M):
        m = re.search(pat, text, flags)
        need(m is not None, f"the report has no line matching {pat[:60]!r}")
        return m
    m = one(r"^# Phase M, (\S+): (\d+) of (\d+) requests counted$")
    f["run"], f["counted"] = m.group(1), (int(m.group(2)), int(m.group(3)))
    crash = rep[rep.index("### The crash rule"):rep.index("## The families")]
    f["crash_lines"] = re.findall(r"^- \S+ against \S+: (\d+) own crashes against the baseline's (\d+);.*: "
                                  r"(not failing|failing)$", crash, re.M)
    f["by_class"] = rep[rep.index("By arm and class (as counted):"):rep.index("### The crash rule")].strip()
    f["xid"] = one(r"^Every Xid line in kernel\.log: (\d+)$").group(1)
    f["no_count"] = one(r"^- requests with no counted attempt after both retry rounds: (\d+)$").group(1)
    f["left_out"] = one(r"^- prompts left out for a counted request with fewer than 32 tokens or an end other than "
                        r"length or stop: (.*)$").group(1)
    m = one(r"rate ([0-9.]+) \(([0-9.]+) to ([0-9.]+), 90 %, \d+ prompts, blocks only\), ([^;]*); text (holds|fails) "
            r"\((\d+) prompts judged, (\d+) differing in every block\); ([\w ]+)$")
    f["kn"] = m.groups()
    fam = rep[rep.index("## The families"):rep.index("### The choice")]
    rows = []
    for r in fam.splitlines():
        c = r.split(" | ")
        if r.startswith("| ") and len(c) == 8 and c[4] != "ratio" and not c[4].startswith("-"):
            lo, hi = DECIMAL.findall(c[5])[:2]
            rows.append({"family": c[0][2:], "comparison": c[1], "prompts": c[2], "blocks": c[3], "ratio": c[4],
                         "lo": lo, "hi": hi, "level": re.search(r"\(([0-9.]+) %\)", c[5]).group(1),
                         "verdict": c[7].rstrip(" |")})
    f["rows"] = rows
    f["by"] = {(r["family"], tuple(int(x) for x in re.findall(r"(?:-n|depth )(\d)", r["comparison"]))): r
               for r in rows}
    m = one(r"^- the reference: depth (\d); near it: (.*); chosen: depth (\d); the new file's setting: depth (\d)$")
    f["reference"], f["chosen"], f["setting"] = int(m.group(1)), int(m.group(3)), int(m.group(4))
    f["near"] = [int(x) for x in re.findall(r"depth (\d)", m.group(2))]
    f["claim"] = one(r"^### The post's claim: (not settled|holds|fails)").group(1)
    f["unsloth"] = one(r"position 1 ([-+][0-9.]+) \((\w+)\), position 2 ([-+][0-9.]+) \((\w+)\), position 3 "
                       r"([-+][0-9.]+) \((\w+)\)").groups()
    acc = {}
    for m in re.finditer(r"^- (\S+): acceptance by draft position (.*) over (\d+) requests; tokens a step "
                         r"([0-9.]+), step cost ([0-9.]+)$", rep, re.M):
        acc[m.group(1)] = {"pos": re.findall(r"position \d ([0-9.]+)", m.group(2)), "tps": m.group(4),
                           "cost": m.group(5)}
    f["acc"] = acc
    f["old"] = dict(re.findall(r"^- (spec-mtpe-n\d-pr33778) against baseline-pr33778: ([0-9.]+) \(", rep, re.M))
    f["vs_h"] = {a: (x, lo, hi) for a, x, lo, hi in re.findall(
        r"^- (\S+) against Phase H's run of it: ([0-9.]+) \(([0-9.]+) to ([0-9.]+), 95 %\)$", rep, re.M)}
    f["tps_head"] = dict((int(d), x) for d, x in re.findall(
        r"^- the head at depth (\d): .*; tokens a step, \S+ against \S+, ([0-9.]+) \(", rep, re.M))
    f["r"] = re.findall(r"^- the (?:head at depth \d|switch): as estimated [0-9.]+ \([0-9.]+ to [0-9.]+\), r "
                        r"([0-9.]+);", rep, re.M)
    f["k"] = one(r"^- the known negative's offset, k = ([0-9.]+) \(").group(1)
    f["texts"] = [(int(d), int(a), int(b)) for d, a, b in re.findall(
        r"^- texts at depth (\d), \S+ against \S+: (\d+) of (\d+) pairs differ", rep, re.M)]
    f["baseline_texts"] = one(r"^- the baselines' texts: (\d+) prompts judged, (\d+) short of \d+ blocks, (\d+) "
                              r"differing in every block; differing in some blocks only: (.*)$").groups()
    f["self"] = re.findall(r"^- (\S+) against itself across blocks: one text in every counted block for (\d+) of the "
                           r"(\d+) prompts", rep, re.M)
    kinds = {}
    for m in re.finditer(r"^  - (\w+): (.*)$", rep, re.M):
        kinds[m.group(1)] = {
            **{("pos", int(n)): v for n, v in re.findall(
                r"positive control spec-mtpe-n(\d)-pr33778-mtp1207 against baseline-pr33778-mtp1207 ([0-9.]+)",
                m.group(2))},
            **{("claim", int(n)): v for n, v in re.findall(
                r"post's claim spec-mtpe-n(\d)-pr33778-mtp1207 against spec-mtpe-n2-pr33778-mtp1207 ([0-9.]+)",
                m.group(2))}}
    f["kinds"] = kinds
    m = one(r"^- over only the prompts whose every request reached (\d+) tokens: \d+ requests, (\d+) prompts left "
            r"out; (.*)$")
    f["cap"], f["cap_out"] = int(m.group(1)), int(m.group(2))
    f["cap_vals"] = re.findall(r"(?:head depth (\d)|post's claim spec-mtpe-n(\d)-pr33778-mtp1207 against "
                               r"spec-mtpe-n2-pr33778-mtp1207) ([0-9.]+) (not judged|[a-z ]+?)(?:;|$)", m.group(3))
    f["windows"] = [(a, int(s), int(w)) for a, s, w in re.findall(
        r"^- (\S+), decode windows: SM (\d+) MHz, (\d+) W,", rep, re.M)]
    pre = rep[rep.index("## Predictions"):rep.index("## Described")]
    f["predictions"] = [(m.group(1), m.group(2), m.group(3) or "")
                        for m in re.finditer(r"^- (\d)\. .*: (hit|miss|not scored)(?: \((.*)\))?$", pre, re.M)]
    dec = rep[rep.index("## Decision"):rep.index("## Predictions")]
    f["later"] = one(r"^- later phases: the (new|old) file, depth (\d); the setting applies to (.*)$", dec).groups()
    f["depth1"] = one(r"^- the depth-1 settings: the (new|old) file, depth (\d)$", dec).groups()
    f["next"] = re.findall(r"^- next: (.*)$", dec, re.M)
    f["stock"] = "- measured with the card at stock clocks (both offsets at 0)" in dec
    return f


# ---- the registration and the run --------------------------------------------------------
def registration() -> str:
    """Phase M's section of PREREGISTRATION.md before its results, joined."""
    text = (ROOT / "PREREGISTRATION.md").read_text(encoding="utf-8")
    m = re.search(r"^## Phase M:.*?(?=^## |\Z)", text, re.M | re.S)
    need(m is not None, "PREREGISTRATION.md has no Phase M section")
    s = m.group(0)
    i = s.find("\n" + RESULTS)
    return joined(s if i < 0 else s[:i])


def reg_facts(reg: str) -> dict:
    def one(pat: str):
        m = re.search(pat, reg)
        need(m is not None, f"the registration has no sentence matching {pat[:60]!r}")
        return m.groups()
    g: dict = {}
    g["cost"] = one(r"\*\*Cost\.\*\* [0-9,]+ requests: ([0-9.]+) to ([0-9.]+) h before")
    g["unsloth"] = one(r"accepting draft positions 1, 2 and 3 of ([0-9.]+), ([0-9.]+) and ([0-9.]+) with the earlier "
                       r"head and ([0-9.]+), ([0-9.]+) and ([0-9.]+) with the new one")
    g["band"] = one(r"the account holds at position 1 if the share moves by no more than ([0-9.]+) either way")[0]
    g["rise"] = one(r"and at positions 2 and 3 if each rises by more than ([0-9.]+)\.")[0]
    g["p3"] = one(r"point estimates rounded to two decimals: depth 1 ([0-9.]+), depth 2 ([0-9.]+) to ([0-9.]+), depth "
                  r"3 ([0-9.]+) to ([0-9.]+)\.")
    g["s7"] = one(r"unsloth's account at depth 3 fails at position 1 \(S: -([0-9.]+)\)")[0]
    g["kn_smoke"] = one(r"Prediction 1 may fail: in the smoke test the new baseline ran at ([0-9.]+) of the old")[0]
    g["near"] = one(r"one-sided ([0-9.]+) % upper bound below ([0-9.]+) ")
    return g


def run_facts(run: Path) -> dict:
    r: dict = {}
    env = (run / "env.txt").read_text(encoding="utf-8")
    r["start"] = datetime.fromisoformat(re.search(r"^date: (\S+)$", env, re.M).group(1))
    r["commit"] = re.search(r"^git: ([0-9a-f]{40}) 0 modified tracked files$", env, re.M).group(1)
    done = json.loads((run / "sq1" / "RUN_COMPLETE.json").read_text(encoding="utf-8"))
    r["end"] = datetime.strptime(done["completed_at"], "%Y-%m-%dT%H:%M:%S%z")
    r["arms"], r["blocks"] = len(done["arms"]), done["repeats"]
    r["prompts"] = done["n_prompts"]
    r["rc"] = datetime.fromisoformat((run / "RUN_COMPLETE").read_text(encoding="utf-8").strip())
    r["driver"] = datetime.strptime(run.name.split("_", 1)[1], "%Y%m%d_%H%M%S")
    r["secs"] = int((r["end"] - r["start"]).total_seconds())
    need((r["end"].date() - r["start"].date()).days == 1 and r["secs"] < 86400, "the square did not end the next day")
    ctl = (run / "m_control_check.txt").read_text(encoding="utf-8").split()
    need(ctl[0] == "pass" and ctl[4] == ctl[7] == r["commit"], "the pilot's control is not a pass on the run's commit")
    r["pilot"] = run.parent / "pilot" / Path(ctl[1]).name
    pilot = json.loads((r["pilot"] / "m_control.json").read_text(encoding="utf-8"))["counts"]
    need(all(not c["crashes"] for c in pilot.values()), "the pilot had a crash")
    r["pilot_requests"] = sum(c["answered"] for c in pilot.values())
    for d in (run, r["pilot"]):
        need((d / "kernel.log").read_text(encoding="utf-8").strip() == "-- No entries --", f"{d.name}: an Xid line")
    off = (run / "offsets.txt").read_text(encoding="utf-8")
    m = re.search(r"checked before the change: .* read '(\d+) (\d+)'", off)
    r["offsets"] = m.groups()
    need("read back '0 0'" in off, "the offsets were not read back as 0")
    r["max"] = re.search(r"graphics (\d+) MHz, memory (\d+) MHz", off).groups()
    need(f"bench/gpu_state.sh --expect-zeroed {r['max'][0]},{r['max'][1]} passed" in off, "--expect-zeroed")
    need(f"read back '{r['offsets'][0]} {r['offsets'][1]}'" in off and "--expect passed after the restore" in off,
         "the offsets were not restored")
    models = (run / "m_models_check.txt").read_text(encoding="utf-8")
    need(models.count("sha256 ok:") == 4 and "(the same file as " in models and models.startswith("link: "),
         "the model check is not the one described")
    for name in ("retries_1.txt", "retries_2.txt"):
        need((run / name).read_text(encoding="utf-8") == "", f"{name} is not empty")
    tags = set()
    for m in re.finditer(r"^\| (\S+) \| \d+ \| ([0-9, ]+) \|$", PIECES.read_text(encoding="utf-8"), re.M):
        if any(150 <= int(x) <= 340 for x in m.group(2).split(", ")):
            tags.add(m.group(1))
    r["piece_prompts"] = len(tags)
    n = 0
    for rec in sorted((run / "sq1").glob("*__rep*.json")):
        n += sum(1 for row in json.loads(rec.read_text(encoding="utf-8"))["rows"] if row.get("tag") in tags)
    r["piece_requests"] = n
    rec = json.loads(RECORD.read_text(encoding="utf-8"))
    need(rec["header_identical"] and not rec["blk40_unchanged"] and rec["built_sha256"] == rec["new_oid"],
         "the record does not show the layer alone changed")
    r["tensors"], r["new_rev"] = len(rec["blk40_changed"]), rec["new_rev"][:8]
    return r


# ---- the texts ---------------------------------------------------------------------------
def texts(run: Path, rep: str | None = None) -> dict[str, str]:
    """{where: text} for every part of the documents that states Phase M's results; `rep` stands
    in for the committed report's text (the tests' doctored reports)."""
    report = ROOT / "analysis" / f"m_report_{run.name}.md"
    need(report.is_file(), f"no committed report {report.name}")
    rep = report.read_text(encoding="utf-8") if rep is None else rep
    f, g, r = facts(rep), reg_facts(registration()), run_facts(run)
    by, acc, k = f["by"], f["acc"], f["kinds"]
    need(f["run"] == run.name, "the report is of another run")
    out: dict[str, str] = {}

    # what every text leans on
    total = f["counted"][1]
    need(f["counted"][0] == total == r["arms"] * r["blocks"] * r["prompts"], "not every request counted")
    need(f["no_count"] == "0" and f["left_out"] == "none", "a request or prompt was left out")
    need(len(f["crash_lines"]) == 8 and {(a, b, v) for a, b, v in f["crash_lines"]} == {("0", "0", "not failing")},
         "an arm crashed")
    need(f["by_class"] == "By arm and class (as counted):" and f["xid"] == "0", "a crash or Xid line")
    need(r["piece_requests"] == r["piece_prompts"] * r["arms"] * r["blocks"], "a piece prompt's request is missing")
    kn = f["kn"]
    need(kn[3] == "within 0.99 to 1.01" and kn[4] == "holds" and kn[7] == "holds", "the known negative did not hold")
    need(f["baseline_texts"] == ("100", "0", "0", "none") and kn[6] == "0", "the baselines' texts differ somewhere")
    need(all(a == b == "100" for _, a, b in f["self"]), "a baseline's text differs across its own blocks")
    head = {d: by[("head", (d,))] for d in (1, 2, 3)}
    pos = {d: by[("positive control", (d,))] for d in range(1, 6)}
    need({p["verdict"] for p in pos.values()} == {"faster; eligible"}, "a new depth not faster and eligible")
    need(float(head[1]["ratio"]) < 1 and head[1]["verdict"].startswith("slower;")
         and "blocks the depth-1 move" in head[1]["verdict"], "the head at depth 1 is not shown slower")
    for d in (2, 3):
        need(float(head[d]["ratio"]) > 1 and head[d]["verdict"].startswith("faster;"), f"head at depth {d}")
    ref = f["reference"]
    need(ref == 3 and f["chosen"] == f["setting"] == 2 and f["near"] == [2, 3, 4, 5], "the choice")
    ch = {d: by[("choice", (d, ref))] for d in (1, 2, 4, 5)}
    need(ch[1]["verdict"] == "more than 2 % slower" and all(ch[d]["verdict"] == "near" for d in (2, 4, 5)),
         "the choice's verdicts")
    need(max(float(p["ratio"]) for p in pos.values()) == float(pos[ref]["ratio"]), "the reference's estimate")
    one_sided, bound = g["near"]
    need(float(ch[2]["hi"]) >= float(bound) > float(ch[1]["hi"]), "the bound against 0.98")
    cl = {d: by[("post's claim", (d, 2))] for d in (3, 4, 5)}
    need(f["claim"] == "not settled" and all(c["verdict"] == "not shown either way" for c in cl.values()),
         "the post's claim")
    sw = by[("switch", (2, 2))]
    need(sw["verdict"].startswith("the new file not shown slower"), "the switch")
    for d in (1, 2, 3):
        o, n = acc[f"spec-mtpe-n{d}-pr33778"]["pos"], acc[f"spec-mtpe-n{d}-pr33778-mtp1207"]["pos"]
        need(float(n[0]) < float(o[0]) and all(float(n[j]) > float(o[j]) for j in range(1, d)),
             f"acceptance by position at depth {d}")
    need([(a, b) for _, a, b in f["texts"]] == [(0, 1000)] * 3, "the heads' texts differ")
    u = f["unsloth"]
    need(u[1::2] == ("holds", "holds", "holds"), "unsloth's account")
    need(u[0].startswith("-") and u[2].startswith("+") and u[4].startswith("+"), "unsloth's directions")
    need(abs(float(u[0])) <= float(g["band"]) < min(float(u[2]), float(u[4])), "unsloth's thresholds")
    o3, n3 = acc["spec-mtpe-n3-pr33778"]["pos"], acc["spec-mtpe-n3-pr33778-mtp1207"]["pos"]
    for kd in ("code", "math"):
        v = [float(k[kd][("pos", d)]) for d in range(1, 6)]
        need(all(a < b for a, b in zip(v, v[1:])), f"{kd} does not rise at every depth")
    for kd in ("brainstorming", "creative_writing", "general_qa"):
        v = [float(k[kd][("pos", d)]) for d in range(1, 6)]
        need(max(v) == v[1] and all(a > b for a, b in zip(v[1:], v[2:])), f"{kd} is not highest at depth 2")
    vs_h = f["vs_h"]
    need(all(float(lo) <= 1 <= float(hi) for _, lo, hi in vs_h.values()) and len(vs_h) == 3, "against Phase H")
    pred = {n: (v, res) for n, v, res in f["predictions"]}
    hits = sorted({n for n, v, _ in f["predictions"] if v == "hit"})
    misses = sorted({n for n, v, _ in f["predictions"] if v == "miss"})
    need(misses == ["3", "6", "7"] and hits == ["1", "2", "4", "5", "8"] and len(f["predictions"]) == 10,
         "the predictions scored")
    p3 = re.findall(r"depth (\d) ([0-9.]+)", pred["3"][1])
    need(p3[0][1] != g["p3"][0] and float(g["p3"][1]) <= float(p3[1][1]) <= float(g["p3"][2])
         and float(g["p3"][3]) <= float(p3[2][1]) <= float(g["p3"][4]), "prediction 3 missed elsewhere")
    need(pred["6"][1] == f"{cl[3]['ratio']}, not shown either way", "prediction 6")
    need(f["later"][:2] == ("new", "2") and f["depth1"] == ("old", "1"), "the decision")
    need(f["next"][0] == "Phase I's registration is revised, before any Phase I data and in a commit of its own, to "
                         "run on the new file." and "Both files are kept on disk." in f["next"]
         and "Phases J and K use the new file." in f["next"], "what comes next")
    need(f["stock"], "not measured at stock clocks")
    need(f["r"] == [f["r"][0]] * 4, "the remainder differs between the head and the switch")
    lv = {x["family"]: x["level"] for x in f["rows"]}
    need(lv["head"] == lv["post's claim"] and lv["positive control"].endswith(".00")
         and lv["switch"].endswith(".00"), "the levels")
    pc_lv, sw_lv, claim_lv = lv["positive control"][:-3], lv["switch"][:-3], lv["post's claim"]
    need({x["prompts"] for x in f["rows"]} == {str(r["prompts"])} and {x["blocks"] for x in f["rows"]}
         == {str(r["blocks"])}, "a row short of prompts or blocks")
    head_pct = f"{(1 - float(head[1]['ratio'])) * 100:.1f}"
    old = f["old"]
    new_tps = [acc[f"spec-mtpe-n{d}-pr33778-mtp1207"]["tps"] for d in range(1, 6)]
    old_tps = [acc[f"spec-mtpe-n{d}-pr33778"]["tps"] for d in (1, 2, 3)]
    win = f["windows"]
    base_w = sorted({w for a, _, w in win if a.startswith("baseline")})
    mtp_w = [w for a, _, w in win if not a.startswith("baseline")]
    sm = [s for _, s, _ in win]
    cap_claim = {int(n): v for _, n, v, _ in f["cap_vals"] if n}
    cap_head = {int(d): v for d, _, v, _ in f["cap_vals"] if d}
    need({j for *_, j in f["cap_vals"]} == {"not judged"} and f["cap_out"] > 10, "the cap's subset is judged")
    pc, words10 = r["prompts"], WORDS[r["blocks"]]
    three = ("brainstorming", "creative_writing", "general_qa")

    # -- PREREGISTRATION.md, the results subsection
    rows = [("known negative", "`baseline-pr33778-mtp1207` against `baseline-pr33778`", kn[0],
             f"{kn[1]} to {kn[2]}", f"{kn[3]}; text {kn[4]}")]
    for d in range(1, 6):
        rows.append(("positive control", f"`spec-mtpe-n{d}-pr33778-mtp1207`", pos[d]["ratio"],
                     f"{pos[d]['lo']} to {pos[d]['hi']}", pos[d]["verdict"]))
    for d in (1, 2, 3):
        v = head[d]["verdict"].split(";")[0] + ("; blocks the depth-1 move" if d == 1 else "")
        rows.append(("head", f"depth {d}", head[d]["ratio"], f"{head[d]['lo']} to {head[d]['hi']}", v))
    for d in (1, 2, 4, 5):
        rows.append(("choice", f"depth {d} against depth {ref}", ch[d]["ratio"], f"{ch[d]['lo']} to {ch[d]['hi']}",
                     ch[d]["verdict"]))
    for d in (3, 4, 5):
        rows.append(("post's claim", f"depth {d} against depth 2", cl[d]["ratio"], f"{cl[d]['lo']} to {cl[d]['hi']}",
                     cl[d]["verdict"]))
    rows.append(("switch", "the new file at depth 2 against the old file at depth 2", sw["ratio"],
                 f"{sw['lo']} to {sw['hi']}", sw["verdict"].split(";")[0]))
    fam_table = "\n".join(["| family | comparison | ratio | interval | verdict |", "|---|---|---|---|---|"]
                          + [f"| {' | '.join(x)} |" for x in rows])
    pdesc = {
        ("1", 0): "1. known negative within 0.99 to 1.01, and no judged prompt's baselines differing in text",
        ("2", 0): "2. every new MTP arm at depths 1 to 3 faster than the new baseline and eligible",
        ("2", 1): "2. the old arms at depths 1 and 2 round to 1.30 and 1.39 over the old baseline",
        ("3", 0): f"3. ratios to the new baseline: depth 1 {g['p3'][0]}, depth 2 {g['p3'][1]} to {g['p3'][2]}, "
                  f"depth 3 {g['p3'][3]} to {g['p3'][4]}",
        ("4", 0): "4. the head rounds to 0.99 to 1.00 at depth 1, 1.01 to 1.07 at depth 2 and 1.12 to 1.20 at depth "
                  "3, and is shown faster at depths 2 and 3",
        ("4", 1): "4. the two heads' texts the same in every pair",
        ("5", 0): "5. Phase A's rule on the new head chooses depth 2",
        ("6", 0): "6. the post's claim fails: depth 3 shown faster than depth 2",
        ("7", 0): "7. unsloth's account at depth 3 fails at position 1 and holds at positions 2 and 3",
        ("8", 0): "8. the switch does not show the new file slower",
    }
    seen: dict[str, int] = {}
    prows = []
    for n, v, res in f["predictions"]:
        i = seen.get(n, 0)
        seen[n] = i + 1
        res = re.sub(r"(?<![\d.,])(\d)(\d{3})(?![\d.,])", r"\1,\2", res)
        prows.append(f"| {pdesc[(n, i)]} | {v}{': ' + res if res else ''} |")
    pred_table = "\n".join(["| prediction | result |", "|---|---|"] + prows)
    tm = r
    hours = f"{tm['secs'] / 3600:.1f}"
    res_parts = [
        RESULTS + DATE,
        para(f"Run `results/{run.name}`, on main at {tm['commit'][:7]}, after the load pilot "
             f"`results/pilot/{tm['pilot'].name}` on the same commit, which the driver's control accepted "
             "(`m_control_check.txt`).",
             f"The driver started at {tm['driver']:%H:%M} on {tm['driver']:%Y-%m-%d}, the square ran from "
             f"{tm['start']:%H:%M:%S} to {tm['end']:%H:%M:%S} the next day ({tm['secs']:,} s, or {hours} h, against "
             f"the {g['cost'][0]} to {g['cost'][1]} h of \"Cost\", which leave out loading a file from disk), and "
             f"the driver wrote `RUN_COMPLETE` at {tm['rc']:%H:%M:%S}.",
             f"Report: `analysis/{report.name}` (`analysis/m_report.py`, which reproduces it byte for byte from the "
             "run's directory).", "The run gives verdicts."),
        para("Before the square the driver checked the old file's two splits and the new first split against their "
             "sha256, and found the new directory's second split to be the old one's file (`m_models_check.txt`).",
             "The card ran at stock clocks throughout.",
             f"The driver read the offsets as {tm['offsets'][0]} and {tm['offsets'][1]}, set both to 0, read back 0 "
             f"and 0, recorded maximum clocks of {int(tm['max'][0]):,} and {int(tm['max'][1]):,} MHz and passed "
             f"`bench/gpu_state.sh --expect-zeroed {tm['max'][0]},{tm['max'][1]}`; at the end it restored "
             f"+{tm['offsets'][0]} and +{tm['offsets'][1]}, read them back and passed `--expect` (`offsets.txt`)."),
        para(f"**Requests and crashes.** {f['counted'][0]:,} of {total:,} requests counted: {WORDS[r['arms']]} arms, "
             f"{words10} blocks, {pc} prompts.",
             "Every request counted at its first attempt, so both retry rounds had nothing to send, and no prompt "
             "was left out by the 32-token or ending rule.",
             "No server crashed and nothing hung: no P, D or O crash in any arm, and `kernel.log` holds no Xid line "
             "(\"-- No entries --\").",
             f"The crash rule finds none of the {WORDS[len(f['crash_lines'])]} MTP arms failing (each 0 own crashes "
             "against its baseline's 0, p 1.0000).",
             f"The {tm['piece_prompts']} prompts processed in a piece of 150 to 340 tokens were answered in all "
             f"{tm['piece_requests']:,} of their requests."),
        para(f"**The families** (ratios; {pc} prompts and {r['blocks']} blocks in every row; 90 % interval for the "
             f"known negative, {pc_lv} % for the positive control, {lv['head']} % for the head and the post's claim, "
             f"{lv['choice']} % for the choice, whose upper end is the registered one-sided {one_sided} % bound, and "
             f"{sw_lv} % for the switch):"),
        fam_table,
        para(f"The known negative held: without speculation the two files' 90 % interval, {kn[1]} to {kn[2]}, lies "
             f"within 0.99 to 1.01, and none of the {kn[5]} prompts judged on text had baselines that differed in any "
             "block.",
             f"The guard took k, the known negative's estimate, as {f['k']}, which left a remainder r of "
             f"{f['r'][0]} for the head at each depth and for the switch.",
             "With the new head, MTP's rate against its own file's baseline was lower at depth 1 and higher at "
             "depths 2 and 3 than with the old head, and its tokens a step moved the same way: "
             f"{listed([f['tps_head'][d] for d in (1, 2, 3)])} (described).",
             f"The two heads gave the same text in all {sum(b for *_, b in f['texts']):,} pairs, "
             f"{f['texts'][0][2]:,} at each depth (described, not judged)."),
        para("**Decision.** Every new MTP arm's lower bound is above 1.01, so all five depths are eligible.",
             f"Depth {ref} has the highest estimate and is the reference; depth 1 is shown more than 2 % slower than "
             "it and depths 2, 4 and 5 are near, so Phase A's rule chooses depth 2, the smallest near depth, and the "
             f"new file's setting is depth {f['setting']}.",
             "Neither `spec-mtpe-n2-pr33778-mtp1207` nor `spec-mtpe-n2-pr33778` fails the crash rule, and the switch "
             "does not show the new file slower than the old file at depth 2, so later phases use the "
             f"{f['later'][0]} file at depth {f['later'][1]}, for {f['later'][2]}.",
             "The head at depth 1 is shown slower with the guard on the old file's side, so requests of 65,536 "
             f"tokens or more, and phases with thinking off or requests in flight, stay at depth {f['depth1'][1]} "
             f"on the {f['depth1'][0]} file.",
             "Both files are kept on disk.",
             "Phase I's registration is to be revised, before any Phase I data and in a commit of its own, to run on "
             "the new file; the setting is depth 2, so Phase I's depth-2 arm stays at depth 2.",
             "Phases J and K use the new file.", "The decision was measured with the card at stock clocks."),
        "**Predictions.**",
        pred_table,
        para(f"Prediction 3 missed at depth 1 alone: its ratio, {pos[1]['ratio']}, rounds to {p3[0][1]}, below the "
             f"{g['p3'][0]} predicted; depths 2 and 3, at {p3[1][1]} and {p3[2][1]}, were in their ranges.",
             f"Prediction 6 missed: depth 3 over depth 2 was {cl[3]['ratio']}, and its {claim_lv}"
             f" % interval, {cl[3]['lo']} to {cl[3]['hi']}, contains 1, so depth 3 was not shown faster.",
             f"Prediction 7 missed at position 1: the share of steps accepting it fell by {u[0][1:]} with the new "
             f"head, within the {g['band']} by which the account holds there, where the smoke test's factors had "
             f"given a fall of {g['s7']}; at positions 2 and 3 it rose by {u[2][1:]} and {u[4][1:]}.",
             "unsloth's account therefore held at all three positions, as U's factors had given.",
             "Predictions 1 and 5, marked as ones that may fail, hit: the new baseline ran at "
             f"{kn[0]} of the old one's rate, not at the smoke test's {g['kn_smoke']}, and depth 2 was chosen with "
             f"depth {ref} the reference."),
        para("**Described, not judged.** Acceptance by draft position, the unweighted mean of each request's `acc "
             "per pos` line: with the new head the first position was accepted less often and the later ones more "
             "often, at every depth run with both heads.",
             f"At depth 1, {acc['spec-mtpe-n1-pr33778-mtp1207']['pos'][0]} against the old head's "
             f"{acc['spec-mtpe-n1-pr33778']['pos'][0]}; at depth 2, "
             f"{listed(acc['spec-mtpe-n2-pr33778-mtp1207']['pos'])} against "
             f"{listed(acc['spec-mtpe-n2-pr33778']['pos'])}; at depth 3, {listed(n3)} against {listed(o3)}.",
             f"On the new file, tokens a step were {listed(new_tps)} at depths 1 to 5; on the old file, "
             f"{listed(old_tps)} at depths 1 to 3.",
             "The step costs of the two heads at the same depth were "
             + ", ".join(f"{acc[f'spec-mtpe-n{d}-pr33778']['cost']} and "
                         f"{acc[f'spec-mtpe-n{d}-pr33778-mtp1207']['cost']} at depth {d}" for d in (1, 2))
             + f", and {acc['spec-mtpe-n3-pr33778']['cost']} and {acc['spec-mtpe-n3-pr33778-mtp1207']['cost']} at "
               "depth 3.",
             f"The old file's MTP arms ran at {listed([old[f'spec-mtpe-n{d}-pr33778'] for d in (1, 2, 3)])} of its "
             "baseline at depths 1 to 3.",
             "The old file's three arms that Phase H ran, against Phase H's run of each: "
             f"{vs_h['baseline-pr33778'][0]} for the baseline, {vs_h['spec-mtpe-n1-pr33778'][0]} at depth 1 and "
             f"{vs_h['spec-mtpe-n2-pr33778'][0]} at depth 2, each 95 % interval containing 1.",
             f"Over only the {pc - f['cap_out']} prompts whose every request reached {f['cap']} tokens "
             f"({f['cap_out']} left out, so none is judged), depths 3, 4 and 5 over depth 2 were "
             f"{listed([cap_claim[d] for d in (3, 4, 5)])}, and the head {listed([cap_head[d] for d in (1, 2, 3)])} "
             "at depths 1 to 3.",
             "By kind of prompt (geometric means of per-request ratios), on code and maths the new file's rate "
             "against no speculation rose at every depth from 1 to 5, from "
             f"{k['code'][('pos', 1)]} and {k['math'][('pos', 1)]} at depth 1 to {k['code'][('pos', 5)]} and "
             f"{k['math'][('pos', 5)]} at depth 5; on brainstorming, creative writing and general questions it was "
             f"highest at depth 2, {listed([k[x][('pos', 2)] for x in three])}, "
             f"and fell to {listed([k[x][('pos', 5)] for x in three])} "
             "at depth 5.",
             f"In decode windows the card ran at a mean SM clock of {min(sm):,} to {max(sm):,} MHz in every arm, at "
             f"{listed([str(w) for w in base_w])} W without speculation and at {min(mtp_w)} to {max(mtp_w)} W with "
             "it."),
    ]
    out["PREREGISTRATION.md, the results"] = "\n\n".join(res_parts)

    # -- the README's Phase M section
    table = "\n".join(
        ["| depth | old file against no speculation | new file against no speculation | new head against old "
         f"({lv['head']} %) | tokens a step, old file | tokens a step, new file |", "|---|---|---|---|---|---|"]
        + [" | ".join([f"| {d}", old.get(f"spec-mtpe-n{d}-pr33778", "not run"), pos[d]["ratio"],
                       f"{head[d]['ratio']} ({head[d]['lo']} to {head[d]['hi']})" if d in head else "not run",
                       acc[f"spec-mtpe-n{d}-pr33778"]["tps"] if d <= 3 else "not run", new_tps[d - 1]]) + " |"
           for d in range(1, 6)])
    sec = [
        README_HEADING,
        para("On 2026-12-07 Qwen published new weights for Qwen4-35B-A3B's MTP layer, and unsloth published new GGUF "
             "files.", "Only the MTP layer differs.",
             f"The new first file of UD-IQ4_XS was built here from the old one: the bytes that hold the layer's "
             f"{tm['tensors']} tensors, and no other tensor, were replaced by the same range fetched at unsloth's new "
             "revision, and the header is the same at both revisions.",
             "The built file's sha256 is the one Hugging Face records for the new revision's file, so the new file "
             "is the old one outside the MTP layer, byte for byte "
             "([record](docs/weights/UD-IQ4_XS-mtp1207.mtp_verify.json)).",
             f"Phase M ran both files on the #33778 build with Phase H's server, requests and {pc} prompts: the old "
             "file without speculation and at depths 1 to 3, the new file without speculation and at depths 1 to 5, "
             f"in {words10} blocks.", "It ran at stock clocks."),
        table,
        para("Each file's ratios are to its own baseline.",
             "The old file's ratios and the tokens a step are described, not judged; each of the new file's depths "
             f"was faster than no speculation, its {pc_lv} % interval above 1.01.",
             "The new head against the old divides each new MTP arm's ratio to its baseline by the old arm's at the "
             "same depth, prompt by prompt and block by block."),
        para(f"All {total:,} requests counted, and none crashed.",
             f"Without speculation the two files' ratio was {kn[0]}, its 90 % interval, {kn[1]} to {kn[2]}, within "
             "0.99 to 1.01, and the two baselines gave the same text for every prompt in every block, so the known "
             "negative held.",
             f"At depth 1 the new head ran at {head[1]['ratio']} of the old head's rate, {head_pct} % slower, and was "
             f"shown slower; at depths 2 and 3 it ran at {head[2]['ratio']} and {head[3]['ratio']} times it and was "
             "shown faster."),
        para("Described, not judged: the new head's drafts were accepted less often than the old head's at the "
             "first draft position and more often at every later one, at each depth run with both heads, and the "
             f"two heads gave the same text in all {sum(b for *_, b in f['texts']):,} request pairs."),
        para(f"Depth {ref} had the highest estimate against no speculation, {pos[ref]['ratio']}, and depth 2 ran at "
             f"{ch[2]['ratio']} of it.",
             "Phase A's rule takes the smallest depth not shown more than 2 % slower than the one with the highest "
             "estimate.",
             f"Depth 2's one-sided upper bound against depth {ref}, {ch[2]['hi']}, is above {bound}, so depth 2 is not "
             "shown more than 2 % slower and the rule chose it.",
             f"Depth 1, at {ch[1]['ratio']} of depth {ref}, was shown more than 2 % slower; depths 4 and 5, at "
             f"{ch[4]['ratio']} and {ch[5]['ratio']}, were not shown more than 2 % slower either."),
        para("A post about the new weights, shared without a link, said that with them depth 2 is \"the sweet "
             "spot\" and that \"3 or 4 are slower\".", f"On this card that is {f['claim']}.",
             f"Against depth 2, depth 3 ran at {cl[3]['ratio']}, depth 4 at {cl[4]['ratio']} and depth 5 at "
             f"{cl[5]['ratio']}, and none was shown faster or slower ({claim_lv} %: "
             f"{cl[3]['lo']} to {cl[3]['hi']}, {cl[4]['lo']} to {cl[4]['hi']} and {cl[5]['lo']} to {cl[5]['hi']}); "
             "depth 2 did not have the highest estimate."),
        para("unsloth's notes for the new files put the gain at draft positions 2 and 3: on one B200 with "
             "UD-Q4_K_XL and three draft tokens, the share of steps accepting positions 1, 2 and 3 went from "
             f"{listed(list(g['unsloth'][:3]))} to {listed(list(g['unsloth'][3:]))}.",
             f"Here at depth 3 it went from {listed(o3)} to {listed(n3)}: down {u[0][1:]} at position 1 and up "
             f"{u[2][1:]} and {u[4][1:]} at positions 2 and 3, so unsloth's account held as registered (position 1 "
             f"within {g['band']} either way, positions 2 and 3 up by more than {g['rise']}).",
             "These are means over requests of each request's shares; unsloth's figures may be pooled over steps."),
        para("Both comparisons, with the post and with unsloth, rest on one RTX 3090 with UD-IQ4_XS, Phase H's "
             f"{pc} prompts, responses of up to {f['cap']} tokens, greedy decoding with thinking on, and one "
             "session."),
        para("By kind of prompt (geometric means of per-request ratios, described, not judged), the new file's rate "
             "against no speculation on code and maths rose at every depth from 1 to 5, from "
             f"{k['code'][('pos', 1)]} and {k['math'][('pos', 1)]} at depth 1 to {k['code'][('pos', 5)]} and "
             f"{k['math'][('pos', 5)]} at depth 5.",
             f"On {listed([KIND[x] for x in three])} it was highest at depth 2, "
             f"{listed([k[x][('pos', 2)] for x in three])}, and fell to {listed([k[x][('pos', 5)] for x in three])} "
             "at depth 5.",
             f"Depth 3 over depth 2 was {k['code'][('claim', 3)]} on code and {k['math'][('claim', 3)]} on maths, "
             f"and {listed([k[x][('claim', 3)] for x in three])} on those three kinds."),
        para("Described, not judged: the old file's baseline and depths 1 and 2 are Phase H's arms, and against "
             f"Phase H's run of each they ran at {vs_h['baseline-pr33778'][0]}, {vs_h['spec-mtpe-n1-pr33778'][0]} "
             f"and {vs_h['spec-mtpe-n2-pr33778'][0]}, each 95 % interval containing 1."),
        para(f"Predictions {listed(hits)} hit; in prediction 2, the old file's depths 1 and 2 round to Phase H's "
             f"{pred['2'][1].replace(', ', ' and ')}.",
             f"Prediction 3 missed because depth 1's ratio rounds to {p3[0][1]}, not the {g['p3'][0]} predicted; "
             "depths 2 and 3 were in their ranges.",
             "Prediction 6 missed because depth 3 was not shown faster than depth 2.",
             f"Prediction 7 missed because the share accepting position 1 fell by {u[0][1:]}, within the "
             f"{g['band']} by which the account holds there, where the smoke test had given a fall of {g['s7']}; the "
             "account held at all three positions."),
        para(f"Later phases use the {f['later'][0]} file at depth {f['later'][1]}, for {f['later'][2]}: the new file "
             f"at depth 2 against the old file at depth 2 was {sw['ratio']} ({sw_lv} %: {sw['lo']} to {sw['hi']}), "
             "not shown slower.",
             "Requests of 65,536 tokens or more, and phases with thinking off or requests in flight, stay on the "
             f"{f['depth1'][0]} file at depth {f['depth1'][1]}, because at depth 1 the new head was shown slower, "
             "with the guard on the old file's side, on these prompts; long prompts, thinking off and requests in flight were not measured.",
             "Phase I's registration is to be revised, before any Phase I data, to run on the new file.",
             "Both files are kept on disk."),
        para("These rates were measured at stock clocks, so they are not comparable with Phases A to F.",
             f"[Verdicts and caveats](PREREGISTRATION.md#phase-m-results-{DATE}),",
             f"[report](analysis/{report.name}),", f"[raw data](results/{run.name})."),
    ]
    out["README.md, the Phase M section"] = "\n\n".join(sec)

    # -- the README's other parts that name Phase M
    out["README.md, the clocks"] = para(
        "**The card is overclocked.** A service on this host adds 100 MHz to the graphics clock and 800 MT/s to the "
        "memory transfer rate at every boot, and every phase up to F ran in that state.",
        "Phases G, H and M and the zeroed half of one diagnostic replay, in [the crashes](#the-crashes), ran with "
        "both offsets at 0, the card's stock clocks.",
        "Compare the numbers of Phases L1 to F with each other, not with those of Phases G, H and M or with a card "
        "at stock clocks "
        "([erratum](PREREGISTRATION.md#erratum-the-card-ran-with-clock-offsets-in-every-phase-2026-12-05)).")
    out["README.md, the status"] = para(
        f"**Status, {DATE}:** phases L1 to L3, A, its replication A2, B, D, E, F, G, H and M have run.",
        "Phases G, H and M ran at stock clocks.")
    out["README.md, what it found"] = para(
        "**Qwen's MTP weights of 2026-12-07 made MTP faster at depths 2 and 3 and slower at depth 1, and depth 2 "
        "stays.**",
        f"With the new MTP layer, decoding ran {pos[2]['ratio']} times as fast as without speculation at depth 2 and "
        f"{pos[3]['ratio']} at depth 3, against {old['spec-mtpe-n2-pr33778']} and {old['spec-mtpe-n3-pr33778']} "
        "with the old one.",
        f"Against each file's own baseline, the new head ran at {head[2]['ratio']} and {head[3]['ratio']} times the "
        f"old head's rate at those depths and at {head[1]['ratio']} at depth 1.",
        f"Phase A's rule chose depth {f['chosen']}, not shown more than 2 % slower than depth {ref}, which had the "
        "highest estimate.",
        f"Later phases use the {f['later'][0]} file at depth {f['later'][1]} for one request at a time; the depth-1 "
        f"settings stay on the {f['depth1'][0]} file.",
        f"Whether depths 3 and 4 are slower than 2, as a post about the new weights said, was {f['claim']}.",
        f"Measured at stock clocks. [M]({ANCHOR})", initial="- ", indent="  ")
    out["README.md, the crashes in what it found"] = para(
        "**In the llama-server phases up to F, 18 to 36 % of runs crashed, all with the card overclocked; at stock "
        "clocks a replay and Phases G, H and M produced no crash.**",
        "Each crash came with an Xid 109 while a prompt was being processed, the signature of a GPU hang that a "
        "replay of prompts alone reproduced, and the server exited.",
        "In a later replay, 44 of 821 prompt requests crashed with the clock offsets and none of 9,147 with both "
        "offsets at 0, although the card ran hotter without them.",
        f"Phases G, H and M, at stock clocks, had no crash in 576, 3,600 and {total:,} requests. "
        "[Crashes](#the-crashes)", initial="- ", indent="  ")
    out["README.md, the row of phases"] = (
        f"| [M]({ANCHOR}) | Do Qwen's MTP weights of 2026-12-07 change MTP, and at which depth? | New head against "
        f"old: {head[1]['ratio']} at depth 1, {head[2]['ratio']} at depth 2, {head[3]['ratio']} at depth 3. Depth "
        f"{f['chosen']} chosen, not shown more than 2 % slower than depth {ref}; later phases use the "
        f"{f['later'][0]} file at depth {f['later'][1]} for one request at a time, the depth-1 settings the "
        f"{f['depth1'][0]} file at depth {f['depth1'][1]}. |")
    out["README.md, Phase H's setting"] = para(
        "Later phases use the #33778 build at depth 2 for one request at a time, with thinking on, on prompts below "
        "65,536 tokens.",
        "Requests of 65,536 tokens or more keep Phase G's depth 1, and phases with thinking off or requests in "
        "flight keep depth 1, as Phase E decided; those depths were chosen on the stock build, and run here on the "
        "#33778 build.",
        f"Phase M kept depth {f['setting']} and moved it to Qwen's MTP weights of 2026-12-07; the depth-1 settings "
        f"stay on the earlier ones ([M]({ANCHOR})).")
    out["README.md, the crashes"] = para(
        "Phase H, also at stock clocks and the default `-ub`, had no crash in 3,600 requests on short prompts, 612 "
        "of them on the 17 prompts processed in part as 150 to 340 tokens at once; it ran no arm with the offsets "
        "either.",
        f"Phase M, on the same prompts, at stock clocks and the default `-ub`, had no crash in {total:,} requests, "
        f"{tm['piece_requests']:,} of them on those {tm['piece_prompts']} prompts, and ran no arm with the offsets.")
    out["README.md, not covered: clocks"] = para(
        "One card on one host, overclocked as described above in every phase but G, H and M.",
        initial="- ", indent="  ")
    out["README.md, not covered: build and weights"] = para(
        "One llama.cpp commit (`a274a3948`), on its own and, from Phase H, with #33778 cherry-picked; one "
        "quantisation (UD-IQ4_XS), from Phase M also with the MTP layer of 2026-12-07.", initial="- ", indent="  ")
    out["README.md, not covered: prompts"] = para(
        "MT-Bench's 40 first turns, short English prompts, in Phases A and D to F, eight documents with one question "
        "each in Phase G, and 100 prompts from dolly, GSM8K and HumanEval in Phases H and M; responses up to 512 "
        "tokens, thinking on, greedy decoding.", initial="- ", indent="  ")
    out["README.md, not covered: sessions"] = para(
        "Each phase's comparisons ran in one session; only Phase A was repeated, as A2, a day later. Phase M's old-file arms "
        "against Phase H's run of them compare two sessions.", initial="- ", indent="  ")
    out["README.md, the GPU row"] = (
        "| GPU | RTX 3090 24 GB, driver 610.43.02, power limit 420 W (the card's default); +100 MHz graphics and +800 "
        "MT/s memory offsets in every phase but G, H and M, which ran at stock clocks |")
    out["README.md, the weights row"] = (
        "| Weights | [`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) at revision "
        "`85a51187`, UD-IQ4_XS, checked by [`fetch_quant.sh`](fetch_quant.sh); from Phase M also the first file of "
        f"revision `{tm['new_rev']}`, whose MTP layer is Qwen's of 2026-12-07, built from the old file and the new "
        "revision's MTP layer and checked against the sha256 Hugging Face records "
        "([record](docs/weights/UD-IQ4_XS-mtp1207.mtp_verify.json)) |")

    # -- docs/xid_findings.md
    out["docs/xid_findings.md, Phase M"] = para(
        f"Phase M, at stock clocks and the default `-ub`, on Phase H's server and prompts, had no crash in its load "
        f"pilot ({tm['pilot_requests']} requests) or its run ({total:,} requests), and the kernel logs of both hold "
        f"no Xid line (PREREGISTRATION.md, \"Phase M results, {DATE}\").",
        f"The {tm['piece_prompts']} prompts processed in a piece of 150 to 340 tokens had {tm['piece_requests']:,} "
        "requests in the run, all answered.",
        "As with Phases G and H, this does not show that the offsets caused the earlier crashes: no arm of Phase M "
        "ran with the offsets.")
    return out


def main(argv: list[str]) -> int:
    if len(argv) != 1:
        raise SystemExit("usage: m_results.py results/m1_<stamp>")
    run = Path(argv[0])
    run = run if run.is_absolute() else ROOT / run
    for name, text in texts(run).items():
        print(f"<!-- {name} -->\n{text}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
