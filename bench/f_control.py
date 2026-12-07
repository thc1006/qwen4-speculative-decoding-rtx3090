"""Phase F's positive control, read from its load pilot's records.

    python3 bench/f_control.py results/pilot/fload_<stamp>
        reads the pilot, writes f_control.json beside it, exits 0 when it passes
    python3 bench/f_control.py --require results/pilot/fload_<stamp> --commit <sha>
        what bench/run_d.sh runs before D_RUN=f1: the control read again from the
        records, the same as f_control.json, passing, from a pilot that ran on
        <sha> with no tracked file modified
    python3 bench/f_control.py --retries results/pilot/fload_<stamp>
        what bench/run_d.sh runs after the pilot's square: the arms whose arm-run
        crashed with an Xid 109 against its server (the pilot's kernel.log), one a
        line, each run once more into f1_retry_<arm>

PREREGISTRATION.md, Phase F, "Load pilot and positive control". The pilot starts
the ten arms, each with GGML_CUDA_GRAPH_DEBUG=1 and LLAMA_TRACE=1 added to its
own environment, at -lv 5, and sends each two requests. A pilot arm-run that
crashes with an Xid 109 is run once more; a second crash fails the control, and
so does any other crash. The run once more must write RUN_COMPLETE.json alone
and hash the same server libraries as the first round. Over each arm's two requests, a step being n - 1 -
accepted per request, accepted the server's count (none for a baseline):

- every arm with the graphs on logs at least one `CUDA graph warmup complete`;
  every -g0 arm logs none of the three graph lines (`warmup complete`, `warmup
  reset`, `update failed`) nor `CUDA Graph id`, over its two requests and over
  its whole log, startup and warm-up included;
- spec-mtpe-n2-p30 and spec-mtpe-n2-p30-r0 log `CUDA graph warmup reset` at
  least 0.15 times a step;
- baseline, spec-mtpe-n1, spec-mtpe-n2 and spec-mtpe-n2-r0 log it at most 0.10
  times a step;
- each -r0 arm's log shows `graph reuse disabled` and `graphs reused = 0` after
  every request, the warm-up's included.

The counts per request are the runner's (`log_graph_counts`, `log_request_counts`),
read from the whole log before it was scrubbed; n, the tokens the request
generated, is the response's. Before that, every one of the ten arm-runs must be
the registered one at the pilot's level: started and not crashed, the argv
analysis/d_report.py requires with -lv 5 in place of -lv 4, its server's
llama.cpp and ggml variables exactly its arm's and the two debug ones, and for
an MTP arm speculation started with the log's n_max, n_min, p_min and
backend_sampling the registered ones. Anything missing or different fails the
control. The comparisons are made in integers.

Also described, not checked: `warmup complete`, `update failed` and
`disabling CUDA graphs` lines a step, and the trace's lines.
"""
from __future__ import annotations

import json
import re
import sys
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import d_report as D  # noqa: E402

PROMPTS = 2           # the load pilot's requests per arm (retest_runner.LOAD_PILOT_PROMPTS)
ARMS = D.RUNS["f1"]["arms"]
RESET_HIGH = (D.F_TRUNC, f"{D.F_TRUNC}-r0")
RESET_MIN = Fraction(15, 100)      # resets a step, at least, where the target graph changes width
RESET_LOW = ("baseline", "spec-mtpe-n1", "spec-mtpe-n2", "spec-mtpe-n2-r0")
RESET_MAX = Fraction(10, 100)      # resets a step, at most, where it keeps its width
DEBUG_ENV = {"GGML_CUDA_GRAPH_DEBUG": "1", "LLAMA_TRACE": "1"}
PILOT_LV = "5"
COUNTS = ("predicted_n", "log_graphs_reused", "log_graphs_reused_delta", "log_warmup_complete",
          "log_warmup_reset", "log_update_failed", "log_disabling", "log_graph_id_reused", "log_trace_lines")
MTP_COUNTS = ("log_draft_calls", "log_gen_drafts", "log_drafted", "log_accepted")
VERDICT = "f_control.json"
# the log lines a -g0 arm shows none of, over its whole log (runner's GRAPH_LINES)
G0_NONE = ("warmup_complete", "warmup_reset", "update_failed", "graph_id_reused")
XID = 109


def read_json(p: Path):
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def suffix(arm: str):
    return D.split_env(D.parse(arm)[0])[1]


def pilot_env(arm: str) -> dict:
    """The llama.cpp and ggml variables the pilot's server for this arm gets."""
    return {**D.env_of(arm), **DEBUG_ENV}


def pilot_argv(man: dict, arm: str) -> list:
    """The argv the report requires of the arm, at the pilot's log level."""
    argv = D.argv_of(man, arm)
    argv[argv.index("-lv") + 1] = PILOT_LV
    return argv


def retry_dir(pilot: Path, arm: str) -> Path:
    return pilot / f"f1_retry_{arm}"


def _isint(x) -> bool:
    return isinstance(x, int) and not isinstance(x, bool) and x >= 0


def _f(x) -> str:
    return "-" if x is None else f"{float(x):.4f}"


def manifest_problem(man, arms: list[str], where: str):
    """Why a pilot's manifest is not the registered pilot of these arms, or None."""
    if not isinstance(man, dict):
        return f"{where}/manifest.json is missing or not JSON"
    want_env = {a: pilot_env(a) for a in arms}
    if not (man.get("load_pilot") is True and man.get("think") == "on" and man.get("graph_debug") is True
            and man.get("log_args") == ["-lv", PILOT_LV] and sorted(man.get("arms") or {}) == sorted(arms)
            and man.get("arm_env") == want_env):
        return (f"{where}/manifest.json is not the pilot of {', '.join(arms)} with thinking on, the graph debug "
                f"variables and -lv {PILOT_LV} (load_pilot {man.get('load_pilot')!r}, think {man.get('think')!r}, "
                f"graph_debug {man.get('graph_debug')!r}, log_args {man.get('log_args')!r}, arms "
                f"{sorted(man.get('arms') or {})}, arm_env {man.get('arm_env')!r})")
    return None


def xid_against(xids, pid) -> bool:
    return bool(xids and pid and any(p == pid and c == XID for _, p, c, _ in xids))


def retries(pilot: Path) -> list[str]:
    """The arms whose pilot arm-run crashed with an Xid 109 against its server and
    has not been run again. SystemExit when one crashed and the kernel log
    cannot be read."""
    xids = D.kernel_xids(pilot)
    out = []
    for arm in ARMS:
        r = read_json(pilot / "f1" / f"{arm}__rep0.json")
        if not (isinstance(r, dict) and r.get("crashed")):
            continue
        if xids is None:
            raise SystemExit(f"{arm} crashed and {pilot.name}/kernel.log cannot be read")
        if xid_against(xids, r.get("server_pid")) and not retry_dir(pilot, arm).exists():
            out.append(arm)
    return out


def checks(arm: str, c: dict) -> list[str]:
    """Every registered check one arm's counts fail."""
    out = []
    if suffix(arm) == "g0":
        lines = {k: c[k] for k in ("complete", "reset", "update_failed", "graph_id") if c[k]}
        if lines:
            out.append(f"{arm}: graphs off and its log shows CUDA graph lines {lines}")
        # the whole log, startup and warm-up included, not only the two requests
        whole = {k: v for k, v in c["whole_log"].items() if k in G0_NONE and v}
        if whole:
            out.append(f"{arm}: graphs off and its whole log shows CUDA graph lines {whole}")
    elif not c["complete"] >= 1:
        out.append(f"{arm}: no `CUDA graph warmup complete` over its two requests")
    per = Fraction(c["reset"], c["steps"]) if c["steps"] > 0 else None
    if arm in RESET_HIGH and not (per is not None and per >= RESET_MIN):
        out.append(f"{arm}: {c['reset']} resets over {c['steps']} steps, fewer than {_f(RESET_MIN)} a step")
    if arm in RESET_LOW and not (per is not None and per <= RESET_MAX):
        out.append(f"{arm}: {c['reset']} resets over {c['steps']} steps, more than {_f(RESET_MAX)} a step")
    if suffix(arm) == "r0":
        if not c["reuse_disabled_lines"] >= 1:
            out.append(f"{arm}: its log does not show `graph reuse disabled`")
        if any(c["reused_after"]):
            out.append(f"{arm}: `graphs reused` {c['reused_after']} after its requests, not 0 after every one")
    return out


def control(pilot: Path) -> dict:
    """The control's verdict and the counts it read, as f_control.json holds them."""
    why: list[str] = []
    env = D.read_text(pilot / "env.txt") or ""
    git = re.search(r"^git: ([0-9a-f]{40}) (\d+) modified tracked files$", env, re.M)
    if not re.search(r"^pilot: load-f1 ", env, re.M):
        why.append("env.txt does not record a Phase F load pilot (pilot: load-f1)")
    if not git:
        why.append("env.txt records no commit")
    if not (pilot / "RUN_COMPLETE").exists():
        why.append("the driver did not write RUN_COMPLETE")
    sub = pilot / "f1"
    if not ((sub / "RUN_COMPLETE.json").exists() or (sub / "RUN_FAILED.json").exists()):
        why.append("the runner wrote neither f1/RUN_COMPLETE.json nor f1/RUN_FAILED.json")
    man = read_json(sub / "manifest.json")
    p = manifest_problem(man, ARMS, "f1")
    if p:
        why.append(p)
    man = man if isinstance(man, dict) else {}
    xids = D.kernel_xids(pilot)
    counts, retried = {}, []
    for arm in ARMS:
        r, m_ = read_json(sub / f"{arm}__rep0.json"), man
        if not isinstance(r, dict):
            why.append(f"{arm}: no record")
            continue
        if r.get("crashed"):
            err = (r["crashed"] or {}).get("error")
            rd = retry_dir(pilot, arm)
            if xids is None:
                why.append(f"{arm}: crashed ({err}), and the kernel log cannot be read")
                continue
            if not xid_against(xids, r.get("server_pid")):
                why.append(f"{arm}: crashed ({err}) without an Xid 109 against its server")
                continue
            r2, m2 = read_json(rd / f"{arm}__rep0.json"), read_json(rd / "manifest.json")
            if not isinstance(r2, dict):
                why.append(f"{arm}: crashed with an Xid 109 and was not run again")
                continue
            if r2.get("crashed"):
                why.append(f"{arm}: crashed with an Xid 109, and again when run once more "
                           f"({(r2['crashed'] or {}).get('error')})")
                continue
            p = manifest_problem(m2, [arm], rd.name)
            if p:
                why.append(p)
            if not (rd / "RUN_COMPLETE.json").exists() or (rd / "RUN_FAILED.json").exists():
                why.append(f"{arm}: {rd.name} did not write RUN_COMPLETE.json alone")
            libs = man.get("server_lib_sha256")
            if not libs or (m2 or {}).get("server_lib_sha256") != libs or r2.get("server_lib_sha256") != libs:
                why.append(f"{arm}: {rd.name} ran with other server libraries than the first round")
            r, m_ = r2, (m2 if isinstance(m2, dict) else {})
            retried.append(arm)
        if m_ and r.get("argv") != pilot_argv(m_, arm):
            why.append(f"{arm}: its argv is not the registered one at -lv {PILOT_LV}")
        senv = r.get("server_env")
        got = ({k: v for k, v in senv.items() if k.startswith(D.F_ENV_PREFIXES)}
               if isinstance(senv, dict) and "error" not in senv else senv)
        if got != pilot_env(arm):
            why.append(f"{arm}: its server's environment shows {got!r}, not {pilot_env(arm)!r}")
        facts = r.get("server_log_facts") or {}
        mtp = D.is_mtp(arm)
        if mtp:
            if not (facts.get("spec_started") and facts.get("spec_stats_types") == ["draft-mtp"]):
                why.append(f"{arm}: its log does not show draft-mtp starting")
            p_ = facts.get("spec_params") or {}
            want = {**D.PARAMS[D.parse(arm)[0]], "backend_sampling": 1}
            bad = {k: p_.get(k) for k in want if D._num(p_.get(k)) != want[k]}
            if bad:
                why.append(f"{arm}: its log shows {bad}, not the registered {want}")
        elif facts.get("spec_lines"):
            why.append(f"{arm}: a baseline whose log shows speculation lines")
        rows = r.get("rows") or []
        need = COUNTS + (MTP_COUNTS if mtp else ())
        lg = r.get("log_graph_facts")
        if len(rows) != PROMPTS or not all(_isint(x.get(k)) for x in rows for k in need) \
                or not isinstance(lg, dict) or not _isint(lg.get("reuse_disabled_lines")) \
                or not (isinstance(lg.get("whole_log"), dict)
                        and all(_isint(lg["whole_log"].get(k)) for k in G0_NONE)) \
                or not (isinstance(lg.get("graphs_reused_warmup"), list) and lg["graphs_reused_warmup"]
                        and all(_isint(v) for v in lg["graphs_reused_warmup"])):
            why.append(f"{arm}: not {PROMPTS} requests with their server counts (graphs reused, the CUDA graph "
                       f"lines{', draft calls, drafts, drafted and accepted tokens' if mtp else ''}) and generated "
                       f"tokens, and the log's own")
            continue
        acc = [x["log_accepted"] if mtp else 0 for x in rows]
        c = {"steps": sum(x["predicted_n"] - 1 - a for x, a in zip(rows, acc)),
             "generated": sum(x["predicted_n"] for x in rows), "accepted": sum(acc),
             "complete": sum(x["log_warmup_complete"] for x in rows),
             "reset": sum(x["log_warmup_reset"] for x in rows),
             "update_failed": sum(x["log_update_failed"] for x in rows),
             "disabling": sum(x["log_disabling"] for x in rows),
             "graph_id": sum(x["log_graph_id_reused"] for x in rows),
             "trace_lines": sum(x["log_trace_lines"] for x in rows),
             "reused_delta": sum(x["log_graphs_reused_delta"] for x in rows),
             "reused_after": list(lg["graphs_reused_warmup"]) + [x["log_graphs_reused"] for x in rows],
             "reuse_disabled_lines": lg["reuse_disabled_lines"],
             "whole_log": {k: lg["whole_log"][k] for k in G0_NONE}}
        counts[arm] = c
        why += checks(arm, c)
    return {"verdict": "fail" if why else "pass", "reasons": why, "pilot": pilot.name,
            "commit": git.group(1) if git else None, "modified": int(git.group(2)) if git else None,
            "counts": counts, "retried": retried}


def main(argv: list[str]) -> int:
    if argv[:1] == ["--retries"]:
        if len(argv) != 2:
            print("usage: f_control.py --retries PILOT_DIR")
            return 2
        try:
            for arm in retries(Path(argv[1])):
                print(arm)
        except SystemExit as e:
            print(e, file=sys.stderr)
            return 1
        return 0
    if argv[:1] == ["--require"]:
        if len(argv) != 4 or argv[2] != "--commit":
            print("usage: f_control.py --require PILOT_DIR --commit SHA")
            return 2
        pilot, sha = Path(argv[1]), argv[3]
        now, saved = control(pilot), read_json(pilot / VERDICT)
        why = []
        if saved is None:
            why.append(f"{pilot.name} has no {VERDICT}: run bench/f_control.py on it")
        elif saved != now:
            why.append(f"{VERDICT} is not what the records give now")
        if now["verdict"] != "pass":
            why.append("the control fails: " + "; ".join(now["reasons"]))
        if now["commit"] != sha:
            why.append(f"the pilot ran on commit {now['commit']}, this tree is {sha}")
        if now["modified"] != 0:
            why.append(f"the pilot ran with {now['modified']} modified tracked files")
        if why:
            print("refused: " + "; ".join(why))
            return 1
        print(f"pass {pilot} commit {sha}")
        return 0
    if len(argv) != 1:
        print("usage: f_control.py PILOT_DIR | --require PILOT_DIR --commit SHA | --retries PILOT_DIR")
        return 2
    pilot = Path(argv[0])
    v = control(pilot)
    (pilot / VERDICT).write_text(json.dumps(v, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Phase F positive control, {pilot.name}: {v['verdict']}")
    for arm, c in v["counts"].items():
        s = c["steps"]

        def per(k):
            return _f(Fraction(c[k], s) if s else None)
        print(f"- {arm}{' (run once more after an Xid 109)' if arm in v['retried'] else ''}: steps {s}, warmup "
              f"resets {c['reset']} ({per('reset')} a step); described: warmup complete {c['complete']} "
              f"({per('complete')} a step), update failed {c['update_failed']} ({per('update_failed')} a step), "
              f"disabling CUDA graphs {c['disabling']} ({per('disabling')} a step), graph id lines {c['graph_id']}, "
              f"trace lines {c['trace_lines']}, graphs reused after each request {c['reused_after']}, "
              f"`graph reuse disabled` lines {c['reuse_disabled_lines']}")
    for r in v["reasons"]:
        print(f"- fails: {r}")
    return 0 if v["verdict"] == "pass" else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
