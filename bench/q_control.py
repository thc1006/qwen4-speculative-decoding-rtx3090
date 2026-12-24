"""Phase Q's load pilot, read from the pilot's records (bench/Q_HARNESS.md, item 5).

    python3 bench/q_control.py results/pilot/qload_<stamp>
        reads the pilot, writes q_control.json beside it, exits 0 when it passes
    python3 bench/q_control.py --require results/pilot/qload_<stamp> --commit <sha>
        what bench/run_d.sh runs before D_RUN=q1: the control read again from the
        records, the same as q_control.json, passing, from a pilot that ran with no
        tracked file modified on <sha> (HEAD), or on an ancestor of it whose tree
        differs in PREREGISTRATION.md alone (analysis/g_report.py's
        `pilot_commit_problems`)

Phase Q's section, "Load pilot" (analysis/q_predictions.py writes it). The pilot (bench/run_d.sh D_PILOT=load-q1) runs each
of the design's arms twice, each time on its own server, with the run's argv and request
bodies, `LLAMA_TRACE=1` in every server's environment, both clock offsets at 0, a warm-up
and Phase N's pilot prompts (the prompt file's first two). The checks:

- Phase N's pilot checks of each server, read for the arm's Phase N arm at its depth
  (bench/q_plan.py `arm_spec`): commit, libraries, mapped objects, argv (a `-prob` arm's with
  `--spec-draft-sampling probabilistic` in place of `greedy`), file, architecture, draft
  context, MTP parameters, warm-up, CPUs, a rendered first prompt that ends with the
  template's opening, memory and time to ready recorded; a log scrubbed of every time, no
  allocation failure, no `Drafts may degrade` line; every streamed request read as Phase I's
  rules require, the log's step counts of each MTP request; a baseline that drafts nothing;
  peak memory at least 512 MiB under the 24,123 MiB CUDA reports.
- `LLAMA_TRACE=1` in every server's environment, and nothing else beyond the runner's own.
- The trace's detector, live: every MTP server logs `accepted x/y draft tokens` lines, no
  baseline logs one, and no server logs a `(restore checkpoint)` one.
- The sampling, by `-lv 4`: each server's log holds one `sampler params` block for its
  warm-up and one for each request, every one its arm's registered sampling (bench/q_plan.py
  `body_fields`: at temperature 1.0 its top_k, top_p and min_p too); each server's `/props`
  gives the file's default sampling (bench/q_probe.py's T1); each row records its arm's
  sampling, its draft sampling, round 0 and that it enters KN1.
- Each MTP arm of arms 3 to 7, in each of its arm-runs, accepts over the two prompts at least
  the floor Phase Q's section gives for its type, the floors analysis/q_predictions.py prints
  from the probe summary the section names by sha256; arm 8 at least Phase N's pilot floor at
  depth 2 (analysis/p_predictions.py `n_pilot_acceptance`).
- Reproducibility: each prompt's text the same in an arm's two arm-runs. A difference between
  two requests KN1's rule would take (each counted as analysis/q_report.py counts a request,
  `LLAMA_TRACE=1` aside, and `kn1_excluded` false) is named so: Phase Q's section then runs no
  phase, while any other difference, after a crash's resend say, allows one more pilot.
- No crash: a crash in the pilot is not retried past, so any crash fails it.

Described, not checked: arm 8's texts against Phase N's depth-2 texts of the same prompts, where
Phase N's records are in this tree (KN3 at the pilot's scale).

The pilot keeps counts and the checks' outcomes, not the timings of a request: a row that keeps
a key outside the pilot's row fails the control.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "bench"))
import d_report as D  # noqa: E402
import g_report as G  # noqa: E402
import n_builds as NB  # noqa: E402
import n_predictions as NP  # noqa: E402
import n_report as NR  # noqa: E402
import p_predictions as PP  # noqa: E402
import q_predictions as Q  # noqa: E402
import q_report as QR  # noqa: E402


def _bench(name: str):
    spec = importlib.util.spec_from_file_location(f"q_control_{name}", ROOT / "bench" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


NC = _bench("n_control")             # Phase N's control: its readings of a pilot server and row
QPL = _bench("q_plan")               # what an arm's name means, the design, the pilot's prompts
AC = _bench("d_argv_check")          # the registered argv of each arm
GC, HC, IC = NC.GC, NC.HC, NC.IC
QP = Q.QP                            # bench/q_probe.py: the log's readings and the file's sampling

BUILD = NR.BUILD
VERDICT = "q_control.json"
SUB = "q1"
TRACE = "LLAMA_TRACE"
MARGIN_MIB = NP.MARGIN_MIB
CUDA_TOTAL_MIB = NP.CUDA_MIB
KERNEL_LOG_CMD = "sudo -n journalctl -k --no-pager -o short-iso --since @{since}"
XID_WAIT_S = 10                       # the runner's default: run_d.sh sets neither
PILOT_TIMEOUT_S = 900                 # bench/retest_runner.py's REQUEST_TIMEOUT_DEFAULT
Q_ROW = ("sampling", "draft_sampling", "q_round", "kn1_excluded", "kn1_why", "log_sampling")
ROW_KEYS = tuple(NC.ROW_KEYS) + Q_ROW
TYPE = dict(Q.ARMS)                   # each arm's probe type, for its floor
FLOORS = re.compile(r"accepts at least half the probe's share of drafted tokens for its type: ((?:[a-z0-9]+ "
                    r"[0-9]\.[0-9]{3}(?:, )?)+); arm 8 at least Phase N's pilot floor at depth 2")
PROBE = re.compile(r"the probe's `summary\.json` \(sha256 `([0-9a-f]{64})`, in `([^`]+)`\)")


def read_json(p: Path):
    return GC.read_json(p)


def registered_floors(sec: str | None = None) -> tuple[dict | None, str | None]:
    """({arm: the least share of drafted tokens its every arm-run accepts over the pilot's prompts}, why not):
    the section's floors by type, each the one analysis/q_predictions.py prints from the probe summary the
    section names, read again by its sha256; arm 8's Phase N's pilot floor at depth 2."""
    sec = QPL.section() if sec is None else sec
    if not sec:
        return None, "PREREGISTRATION.md has no `## Phase Q:` section: the floors are registered after the probe"
    got, src = FLOORS.findall(sec), PROBE.findall(sec)
    if len(got) != 1 or len(src) != 1:
        return None, "Phase Q's section does not give the pilot's floors and the probe's summary, each once"
    stated = dict((t, v) for t, v in (x.split(" ") for x in got[0].split(", ")))
    sha, rel = src[0]
    try:
        summary, have = Q.read_probe(ROOT / rel)
    except (Q.Refused, OSError, ValueError) as e:
        return None, f"the probe's summary the section names cannot be read: {e}"
    if have != sha:
        return None, f"the probe's summary in {rel} has sha256 {have}, not the section's {sha}"
    want = {t: f"{Q.FLOOR_SHARE * summary['C']['types'][t]['acceptance']:.3f}" for t in Q.MTP_TYPES}
    if stated != want:
        return None, f"Phase Q's section gives the floors {stated}, analysis/q_predictions.py {want}"
    try:
        n8 = float(PP.n_pilot_acceptance()["floor"])
    except SystemExit as e:
        return None, f"Phase N's pilot floor cannot be read: {e}"
    out = {a: float(want[t]) for a, t in Q.ARMS if t in want}
    out[Q.ARMS[7][0]] = n8
    return out, None


def server_problem(srv: dict, arm: str, man: dict, want: dict | None, mapped0) -> str | None:
    """Why a pilot server fails the run's server gate (analysis/q_report.py `server_problem`: Phase N's checks of
    a counted request's server, read for the arm's Phase N arm at its depth), after LLAMA_TRACE=1, which every
    pilot server must have and nothing else may add, is checked and taken from its environment."""
    env = srv.get("server_env")
    if not (isinstance(env, dict) and env.get(TRACE) == "1"):
        return f"its server's environment does not hold {TRACE}=1 ({env!r})"
    return QR.server_problem({**srv, "server_env": {k: v for k, v in env.items() if k != TRACE}}, arm, man, want,
                             mapped0)


def sampling_problems(arm: str, k, text: str, n_rows: int, who: str | None = None) -> list[str]:
    """The `-lv 4` sampling lines of one server's log: one for its warm-up and one for each request, each its
    arm's registered sampling (bench/q_probe.py `param_mismatch`); and the trace's lines, live on an MTP server,
    absent on a baseline, never a restore. `who` names the arm-run in the reasons."""
    who = who or arm
    why = []
    facts = QP.log_facts(text)
    sp = facts["sampler_params"]
    body = QPL.body_fields(arm)
    if len(sp) != n_rows + 1:
        why.append(f"{who} instance {k}: its log holds {len(sp)} sampling lines, not one for the warm-up and one for "
                   f"each of its {n_rows} requests")
    for i, logged in enumerate(sp):
        bad = QP.param_mismatch(body, logged)
        if bad:
            why.append(f"{who} instance {k}: its log's sampling line {i} ({'the warm-up' if i == 0 else 'a request'}) "
                       f"is not its arm's: {'; '.join(bad)}")
    if QPL.arm_spec(arm)["depth"]:
        if facts["accepted_lines"] == 0:
            why.append(f"{who} instance {k}: an MTP server whose log holds no `accepted` line with {TRACE}=1: the "
                       f"detector is not live")
    elif facts["accepted_lines"]:
        why.append(f"{who} instance {k}: a baseline whose log holds {facts['accepted_lines']} `accepted` lines")
    if facts["restore_lines"]:
        why.append(f"{who} instance {k}: its log holds {facts['restore_lines']} `(restore checkpoint)` lines")
    return why


def props_problem(srv: dict) -> str | None:
    """The server's /props defaults against the registered ones (bench/q_plan.py `props_problem`)."""
    return QPL.props_problem(srv.get("props_sampling"))


def manifest_problem(man, arms: list[str], want: dict | None, tree: str | None, reg_record: str | None) -> str | None:
    """Why the pilot's manifest is not the registered pilot, or None."""
    if not isinstance(man, dict):
        return f"{SUB}/manifest.json is missing or not JSON"
    q4 = man.get("alt_target")
    need = {"load_pilot": True, "pilot_set": None, "prompt_set": "h100", "kv": "q8_0", "ctx": str(D.CTX),
            "resume": True, "think": "on", "log_args": ["-lv", "4"], "repeats": QPL.PILOT_REPEATS,
            "order_mode": "cyclic", "max_tokens": NP.CAP, "cache_prompt": "off", "logprobs": False,
            "concurrency": 1, "prompt_file_sha256": NR.registered_prompt_sha(), "bin_suffix": NB.SUFFIX,
            "arm_build": {a: BUILD for a in arms}, "build_record": {"path": NB.RECORD_REL, "sha256": reg_record},
            "build_expect": want, "build_tree": tree, "stream": True, "arm_streamed": {a: True for a in arms},
            "request_body": NR.REQUEST_BODY, "client_cpus": NR.CLIENT_CPUS, "model_suffix": NP.SUFFIX4,
            "arm_target": {a: q4 for a in arms}, "target": q4, "only_tags": None,
            "arms": {a: D.flags_of(QPL.arm_spec(a)["n_arm"]) for a in arms},
            "arm_env": {a: {TRACE: "1"} for a in arms}, "q_run": True, "q_design": None, "q_round": 0,
            "llama_trace": True, "temperature": None, "seed": None,
            "arm_sampling": {a: QPL.body_fields(a) for a in arms},
            "arm_draft_sampling": {a: QPL.arm_spec(a)["draft_sampling"] for a in arms},
            "kernel_log_cmd": KERNEL_LOG_CMD, "xid_wait_s": XID_WAIT_S,
            "request_limits": {"all": NP.HANG_S}, "request_timeout_s": PILOT_TIMEOUT_S}
    absent = [k for k in ("pilot_set", "only_tags") if k not in man]
    if absent:
        return f"{SUB}/manifest.json does not record {', '.join(absent)}"
    bad = sorted(k for k, v in need.items() if man.get(k) != v)
    if bad:
        return f"{SUB}/manifest.json is not the registered pilot: {bad}"
    for k in ("model2_suffix", "alt_target2", "n_build", "p_run"):
        if man.get(k) is not None:
            return f"{SUB}/manifest.json names another phase's setting ({k})"
    return None


def n_texts_pilot(tags: list[str]) -> dict:
    """Arm 8's texts against Phase N's depth-2 texts of the same prompts, by sha256 (described): {tag: the
    sha256 of Phase N's one text over its six blocks, or None where they differ}, or {"error": why}."""
    try:
        texts = QP.n_texts("n2")
    except (OSError, ValueError, KeyError) as e:
        return {"error": f"Phase N's records cannot be read: {e}"}
    return {t: (hashlib.sha256(texts[t].encode("utf-8")).hexdigest() if texts.get(t) is not None else None)
            for t in tags}


def control(pilot: Path) -> dict:
    """The control's verdict and what it read, as q_control.json holds it."""
    why: list[str] = []
    env = D.read_text(pilot / "env.txt") or ""
    git = re.search(r"^git: ([0-9a-f]{40}) (\d+) modified tracked files$", env, re.M)
    if not re.search(r"^pilot: load-q1 ", env, re.M):
        why.append("env.txt does not record a Phase Q load pilot (pilot: load-q1)")
    if not git:
        why.append("env.txt records no commit")
    reg = NR.registered_files()
    if reg is None:
        why.append("Phase N's section gives a model file's path, sha256 and size other than once")
    else:
        q4, q4b = reg["qwen4"], reg["qwen4-second"]
        if not (re.search(rf"^new model file: {re.escape(q4[0])} sha256 {q4[1]} \({q4[2]} bytes\)$", env, re.M)
                and re.search(rf"^its second file: {re.escape(q4b[0])} sha256 {q4b[1]} \({q4b[2]} bytes\)$", env,
                              re.M)
                and re.search(r"^model check: checked: 2 files, 2 distinct", env, re.M)):
            why.append("env.txt does not record Qwen4's two files hashed against their registered sha256")
        if re.search(r"^Qwen3\.6's file: ", env, re.M):
            why.append("env.txt records Qwen3.6's file, which Phase Q does not run")
    try:
        design = QPL.design()
    except SystemExit as e:
        design = None
        why.append(f"the registered design cannot be read: {e}")
    arms = list(QPL.FALLBACK_ARMS if design == "6x6" else QPL.ARMS)
    tags = QPL.pilot()
    if not re.search(rf"^Phase Q design: {design}$", env, re.M):
        why.append(f"env.txt does not record the registered design {design}")
    if not re.search(rf"^Phase Q pilot's prompts: {re.escape(','.join(tags))}, each arm {QPL.PILOT_REPEATS} times$",
                     env, re.M):
        why.append("env.txt does not record bench/q_plan.py's pilot prompts and repeats")
    if not re.search(r"^kernel log: read by sudo -n journalctl -k before the run$", env, re.M):
        why.append("env.txt does not record that the kernel log was read before the pilot")
    if not (pilot / "RUN_COMPLETE").exists():
        why.append("the driver did not write RUN_COMPLETE")
    if (pilot / "STOPPED.txt").exists():
        why.append(f"the pilot was stopped: {(D.read_text(pilot / 'STOPPED.txt') or '').strip()}")
    sub = pilot / SUB
    for f, what in (("LOAD_STOPPED.json", "four attempts of a request crashed, a load failure among them"),
                    ("HANG.json", f"a request went unanswered within {NP.HANG_S} s while its server was alive"),
                    ("DRIVER_GONE.json", "the runner found its driver gone"),
                    ("NO_WARMUP.json", "a measured request was about to reach a server with no warm-up"),
                    ("CRASH_GATE_FAILED", "the zeroed check failed after a crash")):
        if (sub / f).exists():
            why.append(f"the pilot stopped: {what} ({f})")
    # the runner's own validation of the matrix: any problem it found is a failed pilot, Phase Q excusing none
    if (sub / "RUN_FAILED.json").exists():
        failed = read_json(sub / "RUN_FAILED.json")
        found = failed.get("problems") if isinstance(failed, dict) else None
        why.append(f"the runner wrote {SUB}/RUN_FAILED.json: "
                   + ("; ".join(map(str, found)) if isinstance(found, list) and found else "no problem read"))
    elif not (sub / "RUN_COMPLETE.json").exists():
        why.append(f"the runner wrote neither {SUB}/RUN_COMPLETE.json nor {SUB}/RUN_FAILED.json")
    build, reg_record, bwhy = NR.read_build()
    want = NR.expected(build) if build is not None else None
    tree = build["tree"] if build is not None else None
    if build is None:
        why.append(bwhy)
    man = read_json(sub / "manifest.json")
    p = manifest_problem(man, arms, want, tree, reg_record)
    if p:
        why.append(p)
    man = man if isinstance(man, dict) else {}
    why += QR.PR.model_problems(man, f"{SUB}/manifest.json:")
    if want is not None and man.get("server_lib_sha256") != {BUILD: want[BUILD]["lib_sha256"]}:
        why.append(f"{SUB}/manifest.json: the libraries beside the binary are not the record's")
    floors, fwhy = registered_floors()
    if fwhy:
        why.append(fwhy)
    opening = NP.files()["qwen4"]["generation_opening"]
    records = {}
    for arm in arms:
        for rep in range(QPL.PILOT_REPEATS):
            r = read_json(sub / f"{arm}__rep{rep}.json")
            if isinstance(r, dict):
                records[(arm, rep)] = r
    mapped0 = next((D.mapped_sig(s) for r in records.values() for s in r.get("servers") or []
                    if "error" not in D.mapped_sig(s)), None)
    if records:
        why += GC.zeroed_problems(pilot, man, list(records.values()))
    counts: dict = {}
    texts: dict = {}
    taken: dict = {}          # {(arm, tag): {arm-run: its text, of a request KN1's rule would take}}
    for arm in arms:
        q = QPL.arm_spec(arm)
        counts[arm] = []
        for rep in range(QPL.PILOT_REPEATS):
            who = f"{arm} rep{rep}"
            r = records.get((arm, rep))
            if r is None:
                why.append(f"{who}: no record")
                continue
            rows = r.get("rows") or []
            crashed = r.get("crashed") if isinstance(r.get("crashed"), list) else []
            servers = r.get("servers") or []
            for c in crashed:
                why.append(f"{who}: a crash in the pilot (class {c.get('class')}, {c.get('phase')}), which is not "
                           f"retried past")
            if len(servers) != 1:
                why.append(f"{who}: {len(servers)} server instances, not one")
            if [x.get("tag") for x in rows] != tags:
                why.append(f"{who}: answered {[x.get('tag') for x in rows]}, not {tags}")
            memory = []
            totals = []
            usable = set()          # server instances whose requests can count
            for s in servers:
                k = s.get("instance")
                p = server_problem(s, arm, man, want, mapped0)
                if p:
                    why.append(f"{who} instance {k}: {p}")
                pp = props_problem(s)
                if pp:
                    why.append(f"{who} instance {k}: {pp}")
                wbad = QP.param_mismatch(QPL.body_fields(arm), s.get("log_sampling_warmup"))
                warm = s.get("warmup") if isinstance(s.get("warmup"), dict) else {}
                if not (p or pp or wbad) and warm.get("ok") is True:
                    usable.add(k)
                if wbad:
                    why.append(f"{who} instance {k}: its warm-up's sampling line, as the runner recorded it, is not "
                               f"its arm's: {'; '.join(wbad)}")
                np_ = s.get("n_pilot") if isinstance(s.get("n_pilot"), dict) else {}
                tail = np_.get("rendered_tail")
                if not (isinstance(tail, str) and tail.endswith(opening)):
                    why.append(f"{who} instance {k}: the prompt it renders for the first prompt ends with "
                               f"{(tail or '')[-len(opening) - 8:]!r}, not its template's opening {opening!r}")
                if not (isinstance(np_.get("rss_mib"), int) and isinstance(np_.get("host_available_mib"), int)):
                    why.append(f"{who} instance {k}: its resident memory and the host's available memory are not "
                               f"recorded")
                if not isinstance(s.get("n_ready_s"), (int, float)):
                    why.append(f"{who} instance {k}: its time from start to ready is not recorded")
                memory.append({"instance": k, "rss_mib": np_.get("rss_mib"),
                               "host_available_mib": np_.get("host_available_mib"), "ready_s": s.get("n_ready_s")})
                text = D.read_text(sub / str(s.get("server_log") or "")) if s.get("server_log") else None
                if text is None:
                    why.append(f"{who} instance {k}: its server log cannot be read")
                    continue
                why += HC.log_problems(who, k, text)
                why += sampling_problems(arm, k, text, sum(1 for x in rows if x.get("server_instance") == k), who)
                totals += [int(x) for x in GC.CUDA_TOTAL.findall(text)]
            peak = (r.get("load_pilot") or {}).get("peak_mib")
            if not totals or len(set(totals)) != 1:
                why.append(f"{who}: its server logs give CUDA's total as {sorted(set(totals))}, not one value")
            else:
                if totals[0] != CUDA_TOTAL_MIB:
                    why.append(f"{who}: its server logs give CUDA's total as {totals[0]} MiB, not the registered "
                               f"{CUDA_TOTAL_MIB}")
                if not isinstance(peak, int) or peak > totals[0] - MARGIN_MIB:
                    why.append(f"{who}: peak {peak} MiB, not at least {MARGIN_MIB} MiB under the {totals[0]} MiB "
                               f"CUDA reports")
            if not q["depth"] and any(x.get("draft_n") or x.get("drafted_any") for x in rows):
                why.append(f"{who}: a baseline whose request drafted tokens")
            for x in rows:
                t = x.get("tag")
                kept = sorted(k for k in x if k not in ROW_KEYS)
                if kept:
                    why.append(f"{who} {t}: the row keeps {kept}")
                if x.get("degrade_lines") != 0:
                    why.append(f"{who} {t}: `{GC.DEGRADE}` lines inside it: {x.get('degrade_lines')}")
                why += [f"{who}: {p}" for p in IC.stream_problems(q["n_arm"], x)]
                if not x.get("n_reasoning_chars"):
                    why.append(f"{who} {t}: its response carries no reasoning text")
                lacks = NR.step_counts_missing(x, q["n_arm"])
                if lacks:
                    why.append(f"{who} {t}: its row lacks the log's step counts {lacks}")
                elif q["depth"] and not x["log_draft_calls"] > 0:
                    why.append(f"{who} {t}: the log counts no draft step for it")
                got = {k: x.get(k) for k in ("sampling", "draft_sampling", "q_round", "kn1_excluded")}
                need = {"sampling": QPL.body_fields(arm), "draft_sampling": q["draft_sampling"], "q_round": 0,
                        "kn1_excluded": False}
                if got != need:
                    why.append(f"{who} {t}: the row records {got}, not {need}")
                # the run counts a request by this field (analysis/q_report.py `sampling_problem`): a pairing that
                # failed here would leave every one of the run's requests out
                bad = QP.param_mismatch(QPL.body_fields(arm), x.get("log_sampling"))
                if bad:
                    why.append(f"{who} {t}: its sampling line, as the runner recorded it on the row, is not its "
                               f"arm's: {'; '.join(bad)}")
                texts.setdefault((arm, t), []).append(x.get("text_sha256"))
                # the report's row rules on what a pilot row keeps of them; they read no window
                streamed = (x.get("streamed") is True and x.get("stream_answered") is True and x.get("stream_ok") is True
                            and x.get("stream_problems") == [] and (x.get("predicted_n") or 0) > 0)
                if (x.get("server_instance") in usable and x.get("kn1_excluded") is False and not bad
                        and x.get("sampling") == QPL.body_fields(arm) and x.get("degrade_lines") == 0 and streamed):
                    taken.setdefault((arm, t), {})[rep] = x.get("text_sha256")
            drafted = sum(x.get("draft_n") or 0 for x in rows)
            accepted = sum(x.get("draft_n_accepted") or 0 for x in rows)
            floor = (floors or {}).get(arm)
            if q["depth"] and floors is not None and floor is not None and [x.get("tag") for x in rows] == tags:
                if not drafted or accepted / drafted < floor:
                    why.append(f"{who}: over the pilot's prompts it accepted {accepted} of {drafted} drafted tokens, "
                               f"less than the registered floor {floor}")
            counts[arm].append({"repeat": rep, "answered": len(rows), "drafted": drafted, "accepted": accepted,
                                "floor": floor, "peak_mib": peak, "instances": len(servers), "memory": memory,
                                "crashes": [{"tag": c.get("tag"), "class": c.get("class"), "phase": c.get("phase")}
                                            for c in crashed]})
    repro = {}
    for (arm, t), hs in sorted(texts.items()):
        same = len(hs) == QPL.PILOT_REPEATS and None not in hs and len(set(hs)) == 1
        differs = len({h for h in taken.get((arm, t), {}).values() if h is not None}) > 1
        repro[f"{arm} {t}"] = "same" if same else "differs" if differs else "not compared"
        if differs:
            why.append(f"{arm} {t}: its text is not the same in the arm's {QPL.PILOT_REPEATS} arm-runs, each from a "
                       f"request KN1's rule would take")
        elif not same:
            why.append(f"{arm} {t}: its text is not shown the same in the arm's {QPL.PILOT_REPEATS} arm-runs, and no two "
                       f"requests KN1's rule would take differ")
    # the seed's known positive: no log line names a request's seed, so arm 2 (seed 43) must answer some pilot
    # prompt otherwise than arm 1 (seed 42), the same body but for the seed
    a1, a2 = QPL.ARMS[0], QPL.ARMS[1]
    seed_differs = [t for t in tags if texts.get((a1, t)) and texts.get((a2, t))
                    and set(texts[(a1, t)]).isdisjoint(texts[(a2, t)])]
    if not seed_differs:
        seen = any(texts.get((a1, t)) and texts.get((a2, t)) for t in tags)
        why.append(("arms 1 and 2 answer every pilot prompt alike" if seen else
                    "no pilot prompt has texts of both arms 1 and 2")
                   + f": nothing shows that seed {QPL.arm_spec(a2)['seed']} took effect")
    # the draft sampling's known positive: a `-prob` arm answers some pilot prompt otherwise than its greedy partner
    for a in [x for x in arms if x.endswith("-prob")]:
        greedy = a.removesuffix("-prob")
        if not any(texts.get((a, t)) and texts.get((greedy, t)) and set(texts[(a, t)]).isdisjoint(texts[(greedy, t)])
                   for t in tags):
            seen = any(texts.get((a, t)) and texts.get((greedy, t)) for t in tags)
            why.append((f"{a} answers every pilot prompt as {greedy} does" if seen else
                        f"no pilot prompt has texts of both {a} and {greedy}")
                       + ": nothing shows that probabilistic drafting took effect")
    kn3 = None
    arm8 = Q.ARMS[7][0]
    if arm8 in arms:
        n = n_texts_pilot(tags)
        if "error" in n:
            kn3 = n
        else:
            kn3 = {}
            for t in tags:
                mine = texts.get((arm8, t)) or []
                kn3[t] = ("not judged" if n[t] is None or not mine else
                          "same" if all(h == n[t] for h in mine) else "differs")
    return {"verdict": "fail" if why else "pass", "reasons": why, "pilot": pilot.name,
            "commit": git.group(1) if git else None, "modified": int(git.group(2)) if git else None,
            "design": design, "counts": counts, "floors": floors, "reproducibility": repro, "kn3_pilot": kn3,
            "seed_differs": seed_differs}


def main(argv: list[str]) -> int:
    if argv[:1] == ["--require"]:
        if len(argv) != 4 or argv[2] != "--commit":
            print("usage: q_control.py --require PILOT_DIR --commit SHA")
            return 2
        pilot, sha = Path(argv[1]), argv[3]
        now, saved = control(pilot), read_json(pilot / VERDICT)
        why = []
        if saved is None:
            why.append(f"{pilot.name} has no {VERDICT}: run bench/q_control.py on it")
        elif saved != json.loads(json.dumps(now)):
            why.append(f"{VERDICT} is not what the records give now")
        if now["verdict"] != "pass":
            why.append("the control fails: " + "; ".join(now["reasons"]))
        why += G.pilot_commit_problems(now["commit"], sha)
        if now["modified"] != 0:
            why.append(f"the pilot ran with {now['modified']} modified tracked files")
        if why:
            print("refused: " + "; ".join(why))
            return 1
        print(f"pass {pilot} pilot commit {now['commit']} run commit {sha}")
        return 0
    if len(argv) != 1:
        print("usage: q_control.py PILOT_DIR | --require PILOT_DIR --commit SHA")
        return 2
    pilot = Path(argv[0])
    v = control(pilot)
    (pilot / VERDICT).write_text(json.dumps(v, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Phase Q load pilot, {pilot.name}: {v['verdict']} (design {v['design']})")
    for arm, runs in v["counts"].items():
        for c in runs:
            print(f"- {arm} rep{c['repeat']}: {c['answered']} requests answered; accepted {c['accepted']} of "
                  f"{c['drafted']} drafted tokens (floor {c['floor']}); peak {c['peak_mib']} MiB; crashes "
                  f"{c['crashes'] or 'none'}")
    for r in v["reasons"]:
        print(f"- fails: {r}")
    return 0 if v["verdict"] == "pass" else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
