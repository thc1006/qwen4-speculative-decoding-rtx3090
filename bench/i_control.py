"""Phase I's load pilot, read from the pilot's records (bench/I_HARNESS.md, item 16).

    python3 bench/i_control.py results/pilot/iload_<stamp>
        reads the pilot, writes i_control.json beside it, exits 0 when it passes
    python3 bench/i_control.py --require results/pilot/iload_<stamp> --commit <sha>
        what bench/run_d.sh runs before D_RUN=i1: the control read again from the
        records, the same as i_control.json, passing, from a pilot that ran with
        no tracked file modified on <sha> (HEAD), or on an ancestor of it whose
        tree differs in PREREGISTRATION.md alone (analysis/g_report.py's
        `pilot_commit_problems`)

PREREGISTRATION.md, Phase I, "Load pilot" as the revision of 2026-12-12 restates
it. The pilot (bench/run_d.sh D_PILOT=load-i1) starts each of the six arms once
on the new model file with the run's argv and request bodies, with both clock
offsets at 0, warms it up and sends the first two prompts of
bench/prompts/h_prompts.jsonl, the first of them in the long set. The registered
checks, Phase H's control's (bench/h_control.py) on the #33778 build: each
server's commit, the libraries' sha256, the MTP arms' logged `n_max`, `n_min`,
`p_min` and `backend_sampling`, a baseline that drafts nothing, peak memory at
least 512 MiB under the 24,123 MiB CUDA reports, and stock clocks; Phase M's
checks of the file: both files hashed against their registered sha256 (env.txt),
the manifest's files, each server's log naming the new file as the model it
loads and each MTP server's draft context created against it, answered or not,
a baseline creating none; and Phase I's: each streamed request meets "Rules" (the runner
checked its stream as it read it: its closing events in order, the fields of
every chunk with `timings`, no counter falling, only the registered chunks
without `timings`, the final `predicted_n` equal to the usage's
`completion_tokens`), and a window's end was placed at every window the
response reaches. The pilot keeps counts and the checks' outcomes, not the
timings (bench/retest_runner.py's I_PILOT_ROW). Recorded, not checked: whether
the streamed and non-streamed depth-2 responses have the same text, the
windows reached and the ends placed late.

A pilot on the old file, such as results/pilot/iload_20261210_001039 (the four
arms registered before the revision), is refused: the revision requires a new
pilot on the new file.
"""
from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import a_report as A  # noqa: E402
import d_report as D  # noqa: E402
import g_report as G  # noqa: E402
import h_report as H  # noqa: E402
import i_report as I  # noqa: E402
import m_report as M  # noqa: E402


def _bench(name: str):
    spec = importlib.util.spec_from_file_location(f"i_control_{name}", ROOT / "bench" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


GC = _bench("g_control")             # the stock-clock check and the pilot's keep rules, Phase G's
HC = _bench("h_control")             # a pilot server's log, Phase H's reading

ARMS = I.ARMS
ALT = I.ALT
ATTEMPTS = GC.ATTEMPTS
TIMEOUT_S = GC.TIMEOUT_S
MARGIN_MIB = GC.MARGIN_MIB
CUDA_TOTAL_MIB = GC.CUDA_TOTAL_MIB
VERDICT = "i_control.json"
SUB = "i1"
PILOT_PROMPTS = 2                    # the first two prompts of the file
# what a pilot row may keep: Phase G's keys and the stream's counts and outcomes
# (bench/retest_runner.py's I_PILOT_ROW, I_PILOT_WINDOW), nothing timed
STREAM_KEYS = frozenset(("streamed", "stream_ok", "stream_answered", "stream_error", "stream_problems",
                         "chunks_timed", "chunks_untimed", "tokens_without_chunk", "n_steps", "text_sha256",
                         "windows"))
WINDOW_KEYS = frozenset(("w", "reached", "placed", "whole", "late_by", "end_n"))
ROW_KEYS = GC.PILOT_ROW_KEYS | STREAM_KEYS


def read_json(p: Path):
    return GC.read_json(p)


def old_file_problem(man) -> str | None:
    """Why the pilot ran the design registered before the revision of 2026-12-12, or None: no
    model suffix (every arm on the old file), or the four arms registered then."""
    if not isinstance(man, dict):
        return None
    arms = sorted(man.get("arms") or {})
    old = sorted(D.RUNS["h1"]["arms"][3:] + [f"{D.RUNS['h1']['arms'][5]}{D.NOSTREAM_SUFFIX}"])
    if man.get("model_suffix") != D.MODEL_SUFFIX or arms == old:
        return (f"{SUB}/manifest.json is a pilot on the old file (model suffix {man.get('model_suffix')!r}, arms "
                f"{arms}): Phase I's revision of 2026-12-12 needs a pilot of its six arms on the new file")
    return None


def manifest_problem(man, want: dict | None, tree: str | None) -> str | None:
    """Why the pilot's manifest is not the registered pilot, or None."""
    if not isinstance(man, dict):
        return f"{SUB}/manifest.json is missing or not JSON"
    need = {"load_pilot": True, "pilot_set": None, "prompt_set": "h100", "kv": "q8_0", "ctx": str(D.CTX),
            "resume": True, "think": "on", "log_args": ["-lv", "4"], "common_args": list(A.COMMON),
            "arms": {a: D.flags_of(a) for a in ARMS}, "arm_env": {}, "repeats": 1, "order_mode": "cyclic",
            "max_tokens": I.MAX_TOKENS, "cache_prompt": "off", "logprobs": False, "concurrency": 1,
            "prompt_file_sha256": I.registered_prompt_sha(), "bin_suffix": f"-{ALT}",
            "arm_build": {a: ALT for a in ARMS},
            "build_record": {"path": H.HB.RECORD_REL, "sha256": I.registered_record_sha()},
            "build_expect": want, "build_tree": tree, "stream": True, "nostream_suffix": D.NOSTREAM_SUFFIX,
            "arm_streamed": {a: a != I.NOSTREAM for a in ARMS}, "request_body": I.REQUEST_BODY,
            "client_cpus": I.CLIENT_CPUS, "model_suffix": D.MODEL_SUFFIX,
            "arm_target": {a: man.get("alt_target") for a in ARMS}}
    bad = {k: man.get(k) for k, v in need.items() if man.get(k) != v}
    if bad:
        return f"{SUB}/manifest.json is not the registered pilot: {sorted(bad)}"
    return None


def stream_problems(arm: str, row: dict) -> list[str]:
    """A pilot row's stream: streamed as its arm says, read to its end within the
    rules, and a window's end placed at every window it reaches."""
    t = row.get("tag")
    if arm == I.NOSTREAM:
        if row.get("streamed") is not False:
            return [f"{arm} {t}: a request of the non-streamed arm was streamed"]
        return [] if row.get("windows") is None else [f"{arm} {t}: a request not streamed keeps windows"]
    why = []
    if row.get("streamed") is not True:
        return [f"{arm} {t}: a request of a streamed arm was not streamed"]
    if row.get("stream_answered") is not True:
        why.append(f"{arm} {t}: its stream was not answered ({row.get('stream_error')})")
    if row.get("stream_problems") != [] or row.get("stream_ok") is not True:
        why.append(f"{arm} {t}: its stream breaks the registration's rules: {row.get('stream_problems')}")
    ws = row.get("windows")
    if not (isinstance(ws, list) and [w.get("w") for w in ws if isinstance(w, dict)] == [1, 2, 3]):
        why.append(f"{arm} {t}: its windows are not recorded")
        return why
    for w in ws:
        if set(w) != WINDOW_KEYS:
            why.append(f"{arm} {t}: window {w.get('w')} keeps {sorted(set(w) - WINDOW_KEYS)} or lacks "
                       f"{sorted(WINDOW_KEYS - set(w))}")
        if w.get("reached") and not w.get("placed"):
            why.append(f"{arm} {t}: the response reaches window {w.get('w')} and its end was not placed")
    n = row.get("predicted_n")
    if not isinstance(n, int):
        why.append(f"{arm} {t}: its length is not recorded, so the windows it reaches are not known")
        return why
    reached = [w.get("w") for w in ws if w.get("reached")]
    want = [w for w, last in I.IS.WINDOWS if w == 1 or n >= last]
    if reached != want:
        why.append(f"{arm} {t}: windows {reached} reached by a response of {n} tokens, not {want}")
    return why


def control(pilot: Path) -> dict:
    """The control's verdict and what it read, as i_control.json holds it."""
    why: list[str] = []
    env = D.read_text(pilot / "env.txt") or ""
    git = re.search(r"^git: ([0-9a-f]{40}) (\d+) modified tracked files$", env, re.M)
    if not re.search(r"^pilot: load-i1 ", env, re.M):
        why.append("env.txt does not record a Phase I load pilot (pilot: load-i1)")
    if not git:
        why.append("env.txt records no commit")
    new = I.registered_new_file()
    if new is None or not re.search(rf"^new model file: {re.escape(new[0])} sha256 {new[1]} \({new[2]} bytes\)$",
                                    env, re.M) or not re.search(r"^model check: checked: 4 files, 3 distinct", env, re.M):
        why.append("env.txt does not record both model files hashed against their registered sha256")
    if not (pilot / "RUN_COMPLETE").exists():
        why.append("the driver did not write RUN_COMPLETE")
    if (pilot / "STOPPED.txt").exists():
        why.append(f"the pilot was stopped: {(D.read_text(pilot / 'STOPPED.txt') or '').strip()}")
    sub = pilot / SUB
    for f, what in (("LOAD_STOPPED.json", "four attempts of a request crashed, a load failure among them"),
                    ("HANG.json", "a request went unanswered within 900 s while its server was alive"),
                    ("DRIVER_GONE.json", "the runner found its driver gone"),
                    ("CRASH_GATE_FAILED", "the zeroed check failed after a crash")):
        if (sub / f).exists():
            why.append(f"the pilot stopped: {what} ({f})")
    if not ((sub / "RUN_COMPLETE.json").exists() or (sub / "RUN_FAILED.json").exists()):
        why.append(f"the runner wrote neither {SUB}/RUN_COMPLETE.json nor {SUB}/RUN_FAILED.json")
    builds, bwhy = I.read_builds()
    want = H.expected(builds) if builds is not None else None
    tree = builds[ALT].get("tree") if builds is not None else None
    if builds is None:
        why.append(bwhy)
    man = read_json(sub / "manifest.json")
    old = old_file_problem(man)
    if old:
        why.append(old)
    p = manifest_problem(man, want, tree)
    if p:
        why.append(p)
    man = man if isinstance(man, dict) else {}
    why += I.model_problems(man, f"{SUB}/manifest.json:")
    if want is not None and man.get("server_lib_sha256") != {b: want[b]["lib_sha256"] for b in H.BUILDS}:
        why.append(f"{SUB}/manifest.json: the libraries beside the two binaries are not the record's")
    order, _ = H.prompt_meta()
    tags = order[:PILOT_PROMPTS]
    long = I.listed_long_set() or []
    if tags[:1] and tags[0] not in long:
        why.append(f"the pilot's first prompt, {tags[0]}, is not in the long set")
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
        f = man.get("alt_target")
        for k, s in servers.items():
            ident = s.get("server_identity") or {}
            got = ident.get("commit") or ""
            if any(x.get("server_instance") == k for x in rows):
                # each server that answered: the run's checks of a counted request's server, the file's among them
                p = I.server_problem(s, arm, man, want, mapped0)
                if p:
                    why.append(f"{arm} instance {k}: {p}")
            else:
                if got and want is not None and not want[ALT]["commit"].startswith(got):
                    why.append(f"{arm} instance {k}: its server log names commit {got!r}, not the {ALT} build's")
                # every server that loaded a model names the new file, answered or not
                if ident.get("model_path") and not M.same_path(ident["model_path"], f):
                    why.append(f"{arm} instance {k}: its server log names the model {ident['model_path']!r}, not the "
                               f"new file {f!r}")
                draft = ident.get("mtp_draft_model")
                if ident.get("model_path") and D.is_mtp(arm) and not M.same_path(draft, f):
                    why.append(f"{arm} instance {k}: its log creates the MTP draft context against {draft!r}, not the "
                               f"new file {f!r}")
                elif not D.is_mtp(arm) and draft:
                    why.append(f"{arm} instance {k}: a baseline whose log creates an MTP draft context")
            facts = s.get("server_log_facts") if isinstance(s.get("server_log_facts"), dict) else {}
            if D.is_mtp(arm) and facts.get("spec_params"):
                need = {**D.PARAMS[D.stem(arm)], "backend_sampling": 1}
                bad = {x: facts["spec_params"].get(x) for x, v in need.items()
                       if D._num(facts["spec_params"].get(x)) != v}
                if bad:
                    why.append(f"{arm} instance {k}: its log shows parameters {bad}, not the registered {need}")
            elif not D.is_mtp(arm) and facts.get("spec_lines"):
                why.append(f"{arm} instance {k}: a baseline whose log shows speculation lines")
        totals = []
        for k, s in servers.items():
            text = D.read_text(sub / str(s.get("server_log") or "")) if s.get("server_log") else None
            if text is None:
                why.append(f"{arm} instance {k}: its server log cannot be read")
                continue
            why += HC.log_problems(arm, k, text)
            totals += [int(x) for x in GC.CUDA_TOTAL.findall(text)]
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
        counts[arm] = {"answered": len(rows), "crashes": [{"tag": c.get("tag"), "attempt": c.get("attempt"),
                                                            "class": c.get("class"), "error": c.get("error")}
                                                           for c in crashed],
                       "reached": {str(w): sum(1 for x in rows for y in x.get("windows") or []
                                               if y.get("w") == w and y.get("reached") and not y.get("whole"))
                                   for w in (1, 2, 3)},
                       "late": sum(1 for x in rows for y in x.get("windows") or []
                                   if isinstance(y.get("late_by"), int) and y["late_by"] > I.DEPTH[arm]),
                       "tokens_without_chunk": sum(x.get("tokens_without_chunk") or 0 for x in rows),
                       "peak_mib": peak, "instances": len(servers)}
    # recorded, not checked: the two depth-2 arms' texts
    same = {}
    for t in tags:
        a = next((x for x in (records.get(I.N2) or {}).get("rows") or [] if x.get("tag") == t), None)
        b = next((x for x in (records.get(I.NOSTREAM) or {}).get("rows") or [] if x.get("tag") == t), None)
        same[t] = (a.get("text_sha256") == b.get("text_sha256")) if a and b else None
    return {"verdict": "fail" if why else "pass", "reasons": why, "pilot": pilot.name,
            "commit": git.group(1) if git else None, "modified": int(git.group(2)) if git else None,
            "counts": counts, "excepted": excepted, "depth_2_text_same": same}


def main(argv: list[str]) -> int:
    if argv[:1] == ["--require"]:
        if len(argv) != 4 or argv[2] != "--commit":
            print("usage: i_control.py --require PILOT_DIR --commit SHA")
            return 2
        pilot, sha = Path(argv[1]), argv[3]
        now, saved = control(pilot), read_json(pilot / VERDICT)
        why = []
        if saved is None:
            why.append(f"{pilot.name} has no {VERDICT}: run bench/i_control.py on it")
        elif saved != now:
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
        print("usage: i_control.py PILOT_DIR | --require PILOT_DIR --commit SHA")
        return 2
    pilot = Path(argv[0])
    v = control(pilot)
    (pilot / VERDICT).write_text(json.dumps(v, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Phase I load pilot, {pilot.name}: {v['verdict']}")
    for arm, c in v["counts"].items():
        print(f"- {arm}: {c['answered']} requests answered on {c['instances']} servers; windows reached past the "
              f"first {c['reached']}; ends placed late {c['late']}; tokens without a chunk "
              f"{c['tokens_without_chunk']}; peak {c['peak_mib']} MiB; crashes "
              f"{[(x['tag'], x['attempt'], x['class'], x['error']) for x in c['crashes']] or 'none'}")
    print(f"- the two depth-2 arms' texts the same: {v['depth_2_text_same']}")
    for x in v["excepted"]:
        print(f"- {x['arm']} {x['tag']}: four attempts, all P or O crashes: {x['attempts']}")
    for r in v["reasons"]:
        print(f"- fails: {r}")
    return 0 if v["verdict"] == "pass" else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
