#!/usr/bin/env python3
"""Phase V's report (PREREGISTRATION.md, "## Phase V:"; bench/V_HARNESS.md, "The report"): the run loaded, the
reasons for no verdicts found, the retries chosen and the report printed.

    python3 analysis/v_report.py results/v1_<stamp> > analysis/v_report_v1_<stamp>.md
        the report: the reasons for no verdicts, the activity reading, the retried arm-runs, the crash rule, the
        control, families E, L and U, each condition's decision, the scored predictions and what is described. A
        function of the run's directory and the committed files it reads, the phase's other committed runs among
        them: the same files give the same bytes. Exit 0: verdicts computed; 1: no verdicts, or no ACTIVITY.txt,
        when nothing is printed on standard output; 2: usage; 3: the report itself crashed, which is never a result.
    python3 analysis/v_report.py --retries 1|2 results/v1_<stamp>
        the arm-runs bench/run_d.sh runs again in that retry round, as analysis/s_report.py's `--retries`.

The loader, the run's gates and the retries are analysis/s_report.py's, run by a copy of that module of this
file's own in which what differs is replaced: the twenty arms and their sub-blocks, the manifest's and the
control's checks (bench/v_control.py), the plan and the prompt file, and the rule for a run that is not run again
(the control for the known negative). The verdicts are analysis/v_judge.py's, the described quantities
analysis/v_described.py's.
"""
from __future__ import annotations

import contextlib
import importlib.util
import io
import re
import sys
import traceback
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "bench"))
import p_report as PR  # noqa: E402
import r_predictions as R  # noqa: E402
import r_report as RR  # noqa: E402
import v_control as VC  # noqa: E402
import v_described as X  # noqa: E402
import v_judge as J  # noqa: E402
import v_plan as VPL  # noqa: E402
import v_predictions as V  # noqa: E402

RUN = "v1"
RUN_DIR = re.compile(rf"{RUN}_\d{{8}}_\d{{6}}")
CRASHED = 3
WORDS = {2: "two", 4: "four"}


def level_of(arm: str) -> int:
    return V.LEVEL.get(J.ARM_OF[arm][0], V.AA_LEVEL)


def schedule_rows() -> list[list[str]]:
    """The square's eight rows as the runner builds them: super-block s's five sub-blocks joined, eighteen arms."""
    sched = V.schedule()
    return [[a for x in sched if x["super"] == s for a in x["arms"]] for s in range(V.SUB_BLOCKS)]


def _s_report():
    """analysis/s_report.py loaded again under another name, with Phase V's names in place of Phase S's."""
    spec = importlib.util.spec_from_file_location("v_report_s_report", ROOT / "analysis" / "s_report.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.RUN, mod.RUN_DIR = RUN, RUN_DIR
    mod.S = types.SimpleNamespace(PROMPTS=V.PROMPTS, PROMPTS_SHA=V.PROMPTS_SHA, SEED=V.SEED,
                                  SUPER_BLOCKS=V.SUB_BLOCKS, schedule=V.schedule, R=R)
    mod.SPL, mod.J = VPL, J
    mod.SC = types.SimpleNamespace(server_problem=VC.SC.server_problem, file_problems=VC.SC.file_problems,
                                   report_problems=VC.report_problems, base=VC.base, SUB=RUN,
                                   KERNEL_LOG_CMD=VC.SC.KERNEL_LOG_CMD, XID_WAIT_S=VC.SC.XID_WAIT_S)
    mod.ARMS, mod.BLOCKS = J.ARMS, range(max(J.SUBS.values()))
    mod.PROMPT_FILE = ROOT / V.PROMPTS
    mod.PROMPT_SENTENCE = re.compile(rf"`{re.escape(V.PROMPTS)}` \(sha256 `([0-9a-f]{{64}})`\)")
    mod.cond_of = lambda arm: J.ARM_OF[arm][0]
    mod.depth_of = lambda arm: J.ARM_OF[arm][1]
    mod.level, mod.thinks = level_of, lambda arm: J.THINKS[J.ARM_OF[arm][0]]
    mod.subs = lambda arm: range(J.SUBS[J.ARM_OF[arm][0]])
    mod.schedule_rows = schedule_rows
    s_manifest_problems = mod.manifest_problems

    def manifest_problems(man: dict, where: str, arms: list[str], square: bool, block: int | None = None) -> list[str]:
        out = s_manifest_problems(man, where, arms, square, block)
        if man.get("v_run") is not True:
            out.append(f"{where} manifest does not record a Phase V run (v_run)")
        return out

    def not_run_again(run_dir: Path, data: dict) -> bool:
        """"Stopped runs and reruns", the control read where it names the known negative: a completed run with no
        breach of the activity rule, a control that failed or could not be estimated, and the registered build,
        files, prompts, design and manifest settings. Read after `gates`, which adds to the material."""
        return (run_dir / "RUN_COMPLETE").exists() and not (run_dir / "STOPPED.txt").exists() \
            and not data["material"] \
            and not all(x["holds"] is True for x in J.control(J.rates(data)).values())

    mod.manifest_problems, mod.not_run_again = manifest_problems, not_run_again
    # the reasons analysis/s_report.py words for Phase S, and its known negative, in this phase's words
    s_load, s_gates, s_rerun_why = mod.load, mod.gates, mod.rerun_why

    def load(run_dir: Path) -> dict:
        data = s_load(run_dir)
        data["problems"], data["material"] = v_words(data["problems"]), v_words(data["material"])
        return data

    def gates(run_dir: Path, data: dict) -> list[str]:
        why = s_gates(run_dir, data)
        data["material"] = v_words(data["material"])
        return v_words(why)

    mod.load, mod.gates, mod.rerun_why = load, gates, lambda name, others: v_words(s_rerun_why(name, others))
    return mod


V_WORDS = (("Phase S's", "Phase V's"), ("s_predictions_output.md", "v_predictions_output.md"),
           ("a known negative that failed or could not be judged",
            "a control that failed or could not be estimated"))


def v_words(reasons: list[str]) -> list[str]:
    out = []
    for x in reasons:
        for old, new in V_WORDS:
            x = x.replace(old, new)
        out.append(x)
    return out


SR = _s_report()
load, gates, retries, analyse = SR.load, SR.gates, SR.retries, SR.analyse
part = RR.part


# ------------------------------------------------------------------ the report ----
def head_lines(run_dir: Path, data: dict) -> list[str]:
    every = sum(len(SR.subs(a)) for a in J.ARMS) * len(data["order"])
    return [f"# Phase V, {run_dir.name}: {len(data['tab'])} of {every} requests counted", ""] + \
        [f"- {n}" for n in data["notes"]]


def arm_run_lines(data: dict) -> list[str]:
    body = ["Every retried sub-block (a retried arm-run is compared within its own sub-block):"]
    retried = [(k, x) for k, x in data["runs"].items() if k[0] != "sq1"]
    order = lambda kv: (SR.ROUNDS.index(kv[0][0]), kv[0][2], J.ARMS.index(kv[0][1]))
    for (rnd, arm, s), x in sorted(retried, key=order):
        state = "counted" if data["counted"].get((arm, s)) == rnd else \
            f"not counted ({x['why'] or 'the retry rule does not make this arm-run'})"
        body.append(f"- {rnd} {arm} sub-block {s}: {state}")
    if not retried:
        body.append("- none")
    body += ["", "Arm-runs not counted for a `Drafts may degrade` line, every round, by arm:", ""]
    body += [f"- {a}: {PR.degrade_runs(data, a)}" for a in J.ARMS]
    missing = [f"{a} sub-block {s}" for s in SR.BLOCKS for a in J.ARMS
               if s in SR.subs(a) and (a, s) not in data["counted"]]
    body += ["", f"Arm-runs with none counted after both retry rounds: {len(missing)}"
                 + (f" ({', '.join(missing)})" if missing else "")]
    return part("Arm-runs", body)


def request_lines(data: dict, judgement: dict) -> list[str]:
    body = [f"- not counted per request, and still in its arm-run's rate: {a['round']} {a['arm']} sub-block "
            f"{a['block']} {a['tag']}: {a['why']}" for a in data["not_counted"]]
    body += [f"- reasoning text with thinking off: {r} {a} sub-block {s} {t}"
             for r, a, s, t in judgement["reasoning"]]
    return part("Requests", body or ["- every response of a counted arm-run counted"])


def control_lines(judgement: dict) -> list[str]:
    body = [f"The mean over {V.AA_SUB_BLOCKS} sub-blocks of the log ratio of name 2's rate to name 1's, no "
            f"speculation at {V.AA_LEVEL} requests in flight against itself; it holds within {V.AA_BAND[0]} to "
            f"{V.AA_BAND[1]}, ends included.", ""]
    for c, x in judgement["control"].items():
        state = "cannot be estimated" if x["holds"] is None else "holds" if x["holds"] else "fails"
        body.append(f"- {J.MODE_TEXT[J.THINKS[c]]}: {state}; ratio {X.ratio(x['m'])} over {x['subs']} sub-blocks "
                    f"({', '.join(X.ratio(v) for v in x['logs']) or 'none'})")
    return part("The control", body)


def verdict_text(c: dict) -> str:
    """What a comparison shows, in the section's words."""
    if not c["judged"]:
        return f"not judged: {c['why']}"
    if c["family"] == "E":
        return ("faster" if c["shown"] else "not shown faster") + \
            (", by more than 1 %" if c["eligible"] else ", not shown by more than 1 %")
    top, bottom = (J.depth_text(d) for d in c["depths"])
    if c["shown"]:
        return f"{top} is shown more than 2 % slower than {bottom}"
    if c["within"]:
        return f"{top} is shown not more than 2 % slower than {bottom} (described, not judged)"
    return f"{top} is not shown more than 2 % slower than {bottom}"


FAMILY_TEXT = {
    "E": f"each depth over no speculation at its condition, {X.X.pct(V.E_LEVEL)} two-sided: faster when the interval "
         "lies above 1, eligible when its lower end is above 1.01",
    "L": f"depth 1 over depth 2, {X.X.pct((1 + V.N_LEVEL) / 2)} one-sided (the ends of the two-sided "
         f"{X.X.pct(V.N_LEVEL)} interval): depth 1 shown more than 2 % slower when the upper end lies below 0.98; "
         "where the lower end lies above 0.98, depth 1 is shown not more than 2 % slower than depth 2 (described, "
         "not judged)",
    "U": "depth 2 over depth 3, L's interval and rule"}


def family_lines(judgement: dict) -> list[str]:
    body = []
    for family, text in FAMILY_TEXT.items():
        rows = []
        for c in judgement["comparisons"]:
            if c["family"] != family:
                continue
            w = c["without"]
            kept = f"{X.ratio(w['m'])} ({X.interval(w)}) over {len(w['subs'])}" if w["m"] is not None \
                else f"{len(w['subs'])} sub-blocks left"
            rows.append([c["cond"], X.comparison_text(c), X.ratio(c["m"]), X.interval(c), len(c["subs"]),
                         X.num(c["df"], ".1f"), kept, verdict_text(c)])
        body += X.section(f"Family {family}: {text}",
                          X.table(["condition", "comparison", "ratio", "interval", "sub-blocks", "df",
                                   "without the sub-blocks where an MTP arm of it repeats a response", "verdict"],
                                  rows))
    return part("The families", body[1:])


def depths_text(depths) -> str:
    return ", ".join(J.depth_text(d) for d in sorted(depths)) or "none"


def decision_lines_of(judgement: dict, cond: str) -> list[str]:
    e = judgement["conditions"][cond]
    think, n = V.THINKS[cond], V.LEVEL[cond]
    if e["depth"] is None:
        said = "the README keeps its setting and says the new prompts did not decide it here" if think else \
            "the phase did not decide it"
        body = [f"- no decision: {said} ({'; '.join(e['why'])})"]
    else:
        body = [f"- the rule gives {J.depth_text(e['depth'])}"]
        if not think:
            body.append(f"- these prompts chose it for {WORDS[n]} requests in flight with thinking off; the choice "
                        "has not been tested on others")
        elif e["borne_out"]:
            within = J.find(judgement["comparisons"], "U", cond, 2)["within"]
            body.append("- the README's depth 2 is borne out here, and depth 2 " + ("was" if within else "was not")
                        + " shown not more than 2 % slower than depth 3")
        else:
            body.append("- the README's depth 2 is not borne out here: the README keeps its setting and says beside it "
                        "that prompts not used to choose it did not bear it out")
    body += [f"- {c['family']}, {X.comparison_text(c)}: {verdict_text(c)}"
             for c in judgement["comparisons"] if c["cond"] == cond]
    if any(v is None and d not in e["failing"] for d, v in e["eligible"].items()):
        body.append("- eligible: not read, as not every depth is judged against no speculation")
    else:
        body.append(f"- eligible: {depths_text(d for d, v in e['eligible'].items() if v)}")
    body.append(f"- failing the crash rule: {depths_text(e['failing'])}")
    rows = [[J.depth_text(d), *(x[r] for r in J.RULES)] for d, x in e["collapses"].items()]
    body += ["", "Repeated responses of each arm, by rule (counted and listed; none removes anything):", ""]
    body += X.table(["arm", *J.RULES], rows)
    return ["", f"### {V.COND_TEXT[cond][0].upper()}{V.COND_TEXT[cond][1:]}", ""] + body


def decision_lines(judgement: dict) -> list[str]:
    body = ["Each decision is for temperature 0, this phase's prompts and responses of up to 2,048 tokens, at stock "
            "clocks and 420 W. This phase changes no setting by itself. Numbers in flight other than two and four "
            "were not measured."]
    for cond in V.CONDITIONS:
        body += decision_lines_of(judgement, cond)
    return part("The decisions", body)


def reading(run_dir: Path) -> int:
    got = analyse(run_dir)
    data, judgement = got["data"], got["judgement"]
    lines = head_lines(run_dir, data) + SR.verdict_lines(judgement) + RR.activity_lines(run_dir) + \
        arm_run_lines(data) + request_lines(data, judgement) + SR.crash_lines(judgement, got["others"]) + \
        control_lines(judgement) + family_lines(judgement) + decision_lines(judgement) + \
        RR.prediction_lines(judgement) + X.render(data, run_dir, judgement)
    print("\n".join(lines))
    return 1 if judgement["gated"] else 0


def crashed() -> int:
    traceback.print_exc(file=sys.stderr)
    print(f"v_report.py crashed: exit {CRASHED}, not a report", file=sys.stderr)
    return CRASHED


def main(argv: list[str]) -> int:
    if argv[:1] == ["--retries"]:
        if len(argv) != 3 or argv[1] not in ("1", "2"):
            print("usage: v_report.py --retries 1|2 RUN_DIR", file=sys.stderr)
            return 2
        try:
            got = retries(Path(argv[2]), int(argv[1]))
        except SystemExit as e:
            print(f"no retries: {e}", file=sys.stderr)
            return 1
        for arm, s in got:
            print(f"{arm} {s}")
        return 0
    if len(argv) != 1 or argv[0].startswith("-"):
        print("usage: v_report.py RUN_DIR | --retries 1|2 RUN_DIR", file=sys.stderr)
        return 2
    run_dir = Path(argv[0])
    if not (run_dir / "ACTIVITY.txt").exists():
        print(f"v_report.py: {run_dir.name} has no ACTIVITY.txt. The activity rule is read before the report is "
              "first printed (Phase R's \"Activity during the run\", which Phase V applies); nothing is printed",
              file=sys.stderr)
        return 1
    # the whole report is written to a buffer and printed only once it is complete
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            rc = reading(run_dir)
    except (Exception, SystemExit):  # noqa: BLE001 - a crash is the report's, never a result
        return crashed()
    sys.stdout.write(RR.scrub(buf.getvalue()))
    return rc


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
