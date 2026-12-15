"""Phase N's load pilot, read from the pilot's records (bench/N_HARNESS.md, item 4).

    python3 bench/n_control.py results/pilot/nload_<stamp>
        reads the pilot, writes n_control.json beside it, exits 0 when it passes
    python3 bench/n_control.py --require results/pilot/nload_<stamp> --commit <sha>
        what bench/run_d.sh runs before D_RUN=n1: the control read again from the
        records, the same as n_control.json, passing, from a pilot that ran with
        no tracked file modified on <sha> (HEAD), or on an ancestor of it whose
        tree differs in PREREGISTRATION.md alone (analysis/g_report.py's
        `pilot_commit_problems`)

PREREGISTRATION.md, Phase N, "Load pilot". The pilot (bench/run_d.sh
D_PILOT=load-n1) starts each of the six arms once with the run's argv and
request bodies, with both clock offsets at 0, warms it up and sends the first
two prompts of bench/prompts/h_prompts.jsonl. The registered checks:

- what Phase I's control confirmed, on this phase's build: each server's commit,
  the libraries' sha256, the MTP arms' logged `n_max`, `n_min`, `p_min` and
  `backend_sampling`, a baseline that drafts nothing, peak memory at least
  512 MiB under the 24,123 MiB CUDA reports, stock clocks, and every streamed
  request read as Phase I's rules require;
- each server's log names its arm's file and the architecture of its header;
  each MTP server creates its draft context against its arm's file; no Qwen3.6
  server places a tensor by `-ot`;
- the prompt each server renders for the first prompt (`/apply-template`) ends
  with the opening its header's template gives (docs/weights/n_files.json,
  `generation_opening`), and each response carries reasoning text;
- every server completed its warm-up request before its first prompt (with
  draft-mtp at this commit a request's output depends on whether its server has
  served one, llama.cpp issue 34210), which `server_problem` of
  analysis/n_report.py checks of each server that answered; and each MTP arm's
  row keeps the log's step counts (draft calls, accept calls, drafts, tokens
  drafted and accepted), in both model families, which the report's described
  cost of a verification step needs;
- MTP works, not only drafts: over its two prompts each MTP arm accepts at least
  the share of drafted tokens the section gives for its depth, read from the
  section; and no Qwen3.6 server's log holds the line a server logs when it
  trims its draft vocabulary (analysis/n_predictions.py's D2T_LOG).

Recorded, not checked: each server's resident memory and the host's available
memory after its warm-up, and each server's time from its start to ready. The
pilot keeps counts and the checks' outcomes, nothing from which a decode rate
could be derived: a row that keeps a timing fails the control.
"""
from __future__ import annotations

import functools
import importlib.util
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "bench"))
import a_report as A  # noqa: E402
import d_report as D  # noqa: E402
import g_report as G  # noqa: E402
import h_report as H  # noqa: E402
import m_report as M  # noqa: E402
import n_builds as NB  # noqa: E402
import n_predictions as NP  # noqa: E402
import n_report as NR  # noqa: E402


def _bench(name: str):
    spec = importlib.util.spec_from_file_location(f"n_control_{name}", ROOT / "bench" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


GC = _bench("g_control")             # the stock-clock check and the pilot's keep rules, Phase G's
HC = _bench("h_control")             # a pilot server's log, Phase H's reading
IC = _bench("i_control")             # a pilot row's stream, Phase I's reading

ARMS = NR.ARMS
BUILD = NR.BUILD
ATTEMPTS = GC.ATTEMPTS
TIMEOUT_S = GC.TIMEOUT_S
MARGIN_MIB = NP.MARGIN_MIB
CUDA_TOTAL_MIB = NP.CUDA_MIB
VERDICT = "n_control.json"
SUB = "n1"
PILOT_PROMPTS = NP.PILOT_PROMPTS
ROW_KEYS = IC.ROW_KEYS
SHARE = re.compile(r"each MTP arm accepts at least ([0-9.]+) times Qwen4's share of drafted tokens accepted over the "
                   r"same prompts in Phase I at its depth, ([0-9.]+) at depth 2 and ([0-9.]+) at depth 3")


def read_json(p: Path):
    return GC.read_json(p)


@functools.lru_cache(maxsize=1)
def phase_i_shares() -> dict:
    """{depth: PILOT_ACCEPT_SHARE times Qwen4's share of drafted tokens accepted over the pilot's prompts
    in Phase I at that depth, rounded as the section prints it}: analysis/n_predictions.py's computation
    from Phase I's committed run."""
    irows, order, iblocks, _ = NP.load_i1()
    out = {}
    for d in NP.DEPTHS:
        rs = [irows[(NP.I_ARM[d], b, t)] for b in iblocks for t in order[:NP.PILOT_PROMPTS]]
        acc = sum(r["draft_n_accepted"] for r in rs) / sum(r["draft_n"] for r in rs)
        out[d] = float(f"{NP.PILOT_ACCEPT_SHARE * acc:.3f}")
    return out


def shares_problem() -> str:
    """Why `registered_shares` gives None, for the control's reason."""
    got = SHARE.findall(NR.section())
    if len(got) != 1:
        return "Phase N's section does not give the share of drafted tokens an MTP arm must accept, once"
    if float(got[0][0]) != NP.PILOT_ACCEPT_SHARE:
        return (f"Phase N's section gives the pilot's factor as {got[0][0]}, not analysis/n_predictions.py's "
                f"{NP.PILOT_ACCEPT_SHARE}")
    try:
        phase_i = phase_i_shares()
    except SystemExit as e:
        return f"Phase I's acceptance over the pilot's prompts cannot be read: {e}"
    return (f"Phase N's section's thresholds {got[0][1]} and {got[0][2]} are not {NP.PILOT_ACCEPT_SHARE} times "
            f"Phase I's acceptance over the pilot's prompts, {phase_i[2]} and {phase_i[3]}")


def registered_shares() -> dict | None:
    """{depth: the least share of drafted tokens an MTP arm must accept over the pilot's prompts},
    read from Phase N's section, its one sentence; None when it is not there once, or its factor is not
    n_predictions' PILOT_ACCEPT_SHARE, or its values are not that factor of Phase I's shares."""
    got = SHARE.findall(NR.section())
    if len(got) != 1 or float(got[0][0]) != NP.PILOT_ACCEPT_SHARE:
        return None
    shares = {2: float(got[0][1]), 3: float(got[0][2])}
    try:
        phase_i = phase_i_shares()
    except SystemExit:
        return None
    return shares if shares == phase_i else None


def manifest_problem(man, want: dict | None, tree: str | None, reg_record: str | None) -> str | None:
    """Why the pilot's manifest is not the registered pilot, or None."""
    if not isinstance(man, dict):
        return f"{SUB}/manifest.json is missing or not JSON"
    need = {"load_pilot": True, "pilot_set": None, "prompt_set": "h100", "kv": "q8_0", "ctx": str(D.CTX),
            "resume": True, "think": "on", "log_args": ["-lv", "4"], "common_args": list(A.COMMON),
            "arms": {a: D.flags_of(a) for a in ARMS}, "arm_env": {}, "repeats": 1, "order_mode": "cyclic",
            "max_tokens": NP.CAP, "cache_prompt": "off", "logprobs": False, "concurrency": 1,
            "prompt_file_sha256": NR.registered_prompt_sha(), "bin_suffix": NB.SUFFIX,
            "arm_build": {a: BUILD for a in ARMS},
            "build_record": {"path": NB.RECORD_REL, "sha256": reg_record},
            "build_expect": want, "build_tree": tree, "stream": True,
            "arm_streamed": {a: True for a in ARMS}, "request_body": NR.REQUEST_BODY,
            "client_cpus": NR.CLIENT_CPUS, "model_suffix": NP.SUFFIX4, "model2_suffix": NP.SUFFIX36,
            "n_build": True, "model2_drop": list(NP.Q4_FLAG), "d2t_log": NP.D2T_LOG,
            "arm_target": {a: NR.arm_file(man, a) for a in ARMS}, "arm_arch": {a: NR.arm_arch(a) for a in ARMS}}
    bad = {k: man.get(k) for k, v in need.items() if man.get(k) != v}
    if bad:
        return f"{SUB}/manifest.json is not the registered pilot: {sorted(bad)}"
    return None


def stream_problems(arm: str, row: dict) -> list[str]:
    """A pilot row's stream, by Phase I's rules for a streamed arm."""
    return IC.stream_problems(arm, row)


def control(pilot: Path) -> dict:
    """The control's verdict and what it read, as n_control.json holds it."""
    why: list[str] = []
    env = D.read_text(pilot / "env.txt") or ""
    git = re.search(r"^git: ([0-9a-f]{40}) (\d+) modified tracked files$", env, re.M)
    if not re.search(r"^pilot: load-n1 ", env, re.M):
        why.append("env.txt does not record a Phase N load pilot (pilot: load-n1)")
    if not git:
        why.append("env.txt records no commit")
    reg = NR.registered_files()
    if reg is None:
        why.append("Phase N's section gives a model file's path, sha256 and size other than once")
    else:
        q4, q36 = reg["qwen4"], reg["qwen36"]
        if not (re.search(rf"^new model file: {re.escape(q4[0])} sha256 {q4[1]} \({q4[2]} bytes\)$", env, re.M)
                and re.search(rf"^Qwen3\.6's file: {re.escape(q36[0])} sha256 {q36[1]} \({q36[2]} bytes\)$", env, re.M)
                and re.search(r"^model check: checked: 3 files, 3 distinct", env, re.M)):
            why.append("env.txt does not record the three model files hashed against their registered sha256")
    if not (pilot / "RUN_COMPLETE").exists():
        why.append("the driver did not write RUN_COMPLETE")
    if (pilot / "STOPPED.txt").exists():
        why.append(f"the pilot was stopped: {(D.read_text(pilot / 'STOPPED.txt') or '').strip()}")
    sub = pilot / SUB
    for f, what in (("LOAD_STOPPED.json", "four attempts of a request crashed, a load failure among them"),
                    ("HANG.json", f"a request went unanswered within {NP.HANG_S} s while its server was alive"),
                    ("DRIVER_GONE.json", "the runner found its driver gone"),
                    ("CRASH_GATE_FAILED", "the zeroed check failed after a crash")):
        if (sub / f).exists():
            why.append(f"the pilot stopped: {what} ({f})")
    if not ((sub / "RUN_COMPLETE.json").exists() or (sub / "RUN_FAILED.json").exists()):
        why.append(f"the runner wrote neither {SUB}/RUN_COMPLETE.json nor {SUB}/RUN_FAILED.json")
    build, reg_record, bwhy = NR.read_build()
    want = NR.expected(build) if build is not None else None
    tree = build["tree"] if build is not None else None
    if build is None:
        why.append(bwhy)
    man = read_json(sub / "manifest.json")
    p = manifest_problem(man, want, tree, reg_record)
    if p:
        why.append(p)
    man = man if isinstance(man, dict) else {}
    why += NR.model_problems(man, f"{SUB}/manifest.json:")
    if want is not None and man.get("server_lib_sha256") != {BUILD: want[BUILD]["lib_sha256"]}:
        why.append(f"{SUB}/manifest.json: the libraries beside the binary are not the record's")
    shares = registered_shares()
    if shares is None:
        why.append(shares_problem())
    order, _ = H.prompt_meta()
    tags = order[:PILOT_PROMPTS]
    files = NP.files()
    records = {}
    for arm in ARMS:
        r = read_json(sub / f"{arm}__rep0.json")
        if isinstance(r, dict):
            records[arm] = r
    mapped0 = next((D.mapped_sig(s) for r in records.values() for s in r.get("servers") or []
                    if "error" not in D.mapped_sig(s)), None)
    if records:
        why += GC.zeroed_problems(pilot, man, list(records.values()))
    counts, excepted = {}, []
    for arm in ARMS:
        model = NR.MODEL[arm]
        r = records.get(arm)
        if r is None:
            why.append(f"{arm}: no record")
            continue
        rows = r.get("rows") or []
        crashed = r.get("crashed") if isinstance(r.get("crashed"), list) else []
        servers = {s.get("instance"): s for s in r.get("servers") or []}
        if not rows:
            why.append(f"{arm}: answered no request, so its server's checks were never made")
        lost = sorted({str(x.get("server_instance")) for x in rows if x.get("server_instance") not in servers})
        if lost:
            why.append(f"{arm}: requests answered by server instance {', '.join(lost)}, which the record does not list")
        f = NR.arm_file(man, arm)
        memory = []
        for k, s in servers.items():
            ident = s.get("server_identity") or {}
            got = ident.get("commit") or ""
            answered = any(x.get("server_instance") == k for x in rows)
            if answered:
                # each server that answered: the run's checks of a counted request's server, its file,
                # its architecture and its draft context among them
                p = NR.server_problem(s, arm, man, want, mapped0)
                if p:
                    why.append(f"{arm} instance {k}: {p}")
            else:
                if got and want is not None and not want[BUILD]["commit"].startswith(got):
                    why.append(f"{arm} instance {k}: its server log names commit {got!r}, not the build's")
                # every server that loaded a model names its arm's file, answered or not
                other = NR.other_file(s, man, arm)
                if other:
                    why.append(f"{arm} instance {k}: its server log names {other}, not its arm's file {f!r}")
                if ident.get("arch") and ident["arch"] != NR.arm_arch(arm):
                    why.append(f"{arm} instance {k}: its server log names the architecture {ident['arch']!r}, not "
                               f"its file's {NR.arm_arch(arm)!r}")
                if ident.get("model_path") and D.is_mtp(arm) and not M.same_path(ident.get("mtp_draft_model"), f):
                    why.append(f"{arm} instance {k}: its log creates the MTP draft context against "
                               f"{ident.get('mtp_draft_model')!r}, not its arm's file {f!r}")
            argv = s.get("argv") if isinstance(s.get("argv"), list) else []
            if model == "qwen36" and any(x in ("-ot", "--override-tensor") for x in argv):
                why.append(f"{arm} instance {k}: a Qwen3.6 server that places a tensor by -ot")
            facts = s.get("server_log_facts") if isinstance(s.get("server_log_facts"), dict) else {}
            if D.is_mtp(arm) and facts.get("spec_params"):
                need = {**D.PARAMS[D.stem(arm)], "backend_sampling": 1}
                bad = {x: facts["spec_params"].get(x) for x, v in need.items()
                       if D._num(facts["spec_params"].get(x)) != v}
                if bad:
                    why.append(f"{arm} instance {k}: its log shows parameters {bad}, not the registered {need}")
            elif not D.is_mtp(arm) and facts.get("spec_lines"):
                why.append(f"{arm} instance {k}: a baseline whose log shows speculation lines")
            if model == "qwen36" and facts.get("d2t_trim") is not False:
                why.append(f"{arm} instance {k}: its log's facts do not say that it did not trim its draft vocabulary "
                           f"({facts.get('d2t_trim')!r})")
            np_ = s.get("n_pilot") if isinstance(s.get("n_pilot"), dict) else None
            if answered:
                opening = files[model]["generation_opening"]
                tail = (np_ or {}).get("rendered_tail")
                if not (isinstance(tail, str) and tail.endswith(opening)):
                    why.append(f"{arm} instance {k}: the prompt it renders for the first prompt ends with "
                               f"{(tail or '')[-len(opening) - 8:]!r}, not its template's opening {opening!r}")
                if not (np_ and isinstance(np_.get("rss_mib"), int) and isinstance(np_.get("host_available_mib"), int)):
                    why.append(f"{arm} instance {k}: its resident memory and the host's available memory are not "
                               f"recorded")
                if not isinstance(s.get("n_ready_s"), (int, float)):
                    why.append(f"{arm} instance {k}: its time from start to ready is not recorded")
            if np_:
                memory.append({"instance": k, "rss_mib": np_.get("rss_mib"),
                               "host_available_mib": np_.get("host_available_mib"), "ready_s": s.get("n_ready_s")})
        totals = []
        for k, s in servers.items():
            text = D.read_text(sub / str(s.get("server_log") or "")) if s.get("server_log") else None
            if text is None:
                why.append(f"{arm} instance {k}: its server log cannot be read")
                continue
            why += HC.log_problems(arm, k, text)
            totals += [int(x) for x in GC.CUDA_TOTAL.findall(text)]
            if model == "qwen36" and NP.D2T_LOG in text:
                why.append(f"{arm} instance {k}: its log holds \"{NP.D2T_LOG}\"")
        if any(c.get("alloc_failure") for c in crashed):
            why.append(f"{arm}: a crash with an allocation failure, a failed memory margin")
        if D.is_baseline(arm) and any(x.get("draft_n") or x.get("drafted_any") for x in rows):
            why.append(f"{arm}: a baseline whose request drafted tokens")
        peak = (r.get("load_pilot") or {}).get("peak_mib")
        if not totals or len(set(totals)) != 1:
            why.append(f"{arm}: its server logs give CUDA's total as {sorted(set(totals))}, not one value")
        else:
            if totals[0] != CUDA_TOTAL_MIB:
                why.append(f"{arm}: its server logs give CUDA's total as {totals[0]} MiB, not the registered "
                           f"{CUDA_TOTAL_MIB}")
            if not isinstance(peak, int) or peak > totals[0] - MARGIN_MIB:
                why.append(f"{arm}: peak {peak} MiB, not at least {MARGIN_MIB} MiB under the {totals[0]} MiB CUDA "
                           f"reports")
        by_tag = {x.get("tag"): x for x in rows}
        for t in tags:
            mine = [c for c in crashed if c.get("tag") == t]
            if t in by_tag:
                if len(mine) >= ATTEMPTS:
                    why.append(f"{arm} {t}: answered after {len(mine)} crashes, more than {ATTEMPTS} attempts")
                continue
            cls = [G.crash_class(c.get("xid_codes"), bool(c.get("n4_checkpoint"))) if c.get("kernel_log_read")
                   else "O" for c in mine]
            if len(mine) == ATTEMPTS and all(x in ("P", "O") for x in cls) and t in (r.get("unanswered") or []):
                excepted.append({"arm": arm, "tag": t, "attempts": [
                    {"attempt": c.get("attempt"), "class": x, "phase": c.get("phase"), "error": c.get("error")}
                    for c, x in zip(mine, cls)]})
                continue
            why.append(f"{arm} {t}: not answered within {ATTEMPTS} attempts and {TIMEOUT_S} s "
                       f"(crashes {cls or 'none'})")
        for x in rows:
            t = x.get("tag")
            if t not in tags:
                why.append(f"{arm}: {t} is not a request of the pilot's list")
                continue
            if x.get("degrade_lines") != 0:
                why.append(f"{arm} {t}: `{GC.DEGRADE}` lines inside it: {x.get('degrade_lines')}")
            kept = sorted(k for k in x if k not in ROW_KEYS)
            if kept:
                why.append(f"{arm} {t}: the row keeps {kept}")
            why += stream_problems(arm, x)
            if not x.get("n_reasoning_chars"):
                why.append(f"{arm} {t}: its response carries no reasoning text")
            lacks = NR.step_counts_missing(x, arm)
            if lacks:
                why.append(f"{arm} {t}: its row lacks the log's step counts {lacks}: the server's statistics lines "
                           f"did not pair with its requests")
            elif D.is_mtp(arm) and not x["log_draft_calls"] > 0:
                why.append(f"{arm} {t}: the log counts no draft step for it")
        drafted = sum(x.get("draft_n") or 0 for x in rows)
        accepted = sum(x.get("draft_n_accepted") or 0 for x in rows)
        share = accepted / drafted if drafted else None
        if D.is_mtp(arm) and shares is not None and sorted(x.get("tag") for x in rows) != sorted(tags):
            # the registration's share is over the two prompts: a prompt excused under Phase G's rule
            # leaves it unmeasured, which fails the pilot
            why.append(f"{arm}: acceptance not measured on both prompts (answered "
                       f"{sorted(str(x.get('tag')) for x in rows)})")
        elif D.is_mtp(arm) and shares is not None:
            least = shares[D.depth(arm)]
            if share is None or share < least:
                why.append(f"{arm}: over its {len(rows)} prompts it accepted {accepted} of {drafted} drafted tokens, "
                           f"less than the registered share {least}")
        counts[arm] = {"answered": len(rows), "crashes": [{"tag": c.get("tag"), "attempt": c.get("attempt"),
                                                            "class": c.get("class"), "error": c.get("error")}
                                                           for c in crashed],
                       "drafted": drafted, "accepted": accepted,
                       "tokens_without_chunk": sum(x.get("tokens_without_chunk") or 0 for x in rows),
                       "peak_mib": peak, "instances": len(servers), "memory": memory}
    return {"verdict": "fail" if why else "pass", "reasons": why, "pilot": pilot.name,
            "commit": git.group(1) if git else None, "modified": int(git.group(2)) if git else None,
            "counts": counts, "excepted": excepted, "shares": shares}


def main(argv: list[str]) -> int:
    if argv[:1] == ["--require"]:
        if len(argv) != 4 or argv[2] != "--commit":
            print("usage: n_control.py --require PILOT_DIR --commit SHA")
            return 2
        pilot, sha = Path(argv[1]), argv[3]
        now, saved = control(pilot), read_json(pilot / VERDICT)
        why = []
        if saved is None:
            why.append(f"{pilot.name} has no {VERDICT}: run bench/n_control.py on it")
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
        print("usage: n_control.py PILOT_DIR | --require PILOT_DIR --commit SHA")
        return 2
    pilot = Path(argv[0])
    v = control(pilot)
    (pilot / VERDICT).write_text(json.dumps(v, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Phase N load pilot, {pilot.name}: {v['verdict']}")
    for arm, c in v["counts"].items():
        mem = "; ".join(f"resident {m['rss_mib']} MiB, host available {m['host_available_mib']} MiB, ready after "
                        f"{m['ready_s']} s" for m in c["memory"])
        print(f"- {arm}: {c['answered']} requests answered on {c['instances']} servers; accepted {c['accepted']} of "
              f"{c['drafted']} drafted tokens; tokens without a chunk {c['tokens_without_chunk']}; peak "
              f"{c['peak_mib']} MiB; {mem or 'no memory record'}; crashes "
              f"{[(x['tag'], x['attempt'], x['class'], x['error']) for x in c['crashes']] or 'none'}")
    for x in v["excepted"]:
        print(f"- {x['arm']} {x['tag']}: four attempts, all P or O crashes: {x['attempts']}")
    for r in v["reasons"]:
        print(f"- fails: {r}")
    return 0 if v["verdict"] == "pass" else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
