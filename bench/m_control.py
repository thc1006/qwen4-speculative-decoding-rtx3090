"""Phase M's load pilot and its control, read from the pilot's records.

    python3 bench/m_control.py results/pilot/mload_<stamp>
        reads the pilot, writes m_control.json beside it, exits 0 when it passes
    python3 bench/m_control.py --require results/pilot/mload_<stamp> --commit <sha>
        what bench/run_d.sh runs before D_RUN=m1: the control read again from the
        records, the same as m_control.json, passing, from a pilot that ran with
        no tracked file modified on <sha> (HEAD), or on an ancestor of it whose
        tree differs in PREREGISTRATION.md alone (analysis/g_report.py's
        `pilot_commit_problems`)

PREREGISTRATION.md, Phase M, "Load pilot". The pilot (bench/run_d.sh
D_PILOT=load-m1) starts each of the ten arms once with the run's argv, with both
clock offsets at 0, warms it up and sends the first two prompts of
bench/prompts/h_prompts.jsonl. The registered checks, Phase H's control's:

- each server's log names the #33778 build's commit, and the build's libraries
  have its record's sha256 (the manifest's and every server's);
- each MTP arm logs `n_max=<depth>, n_min=1, p_min=0.00` and
  `backend_sampling=1`, and each baseline drafted nothing (no row drafted, no
  speculation line in its log);
- every arm's peak is at least 512 MiB under the 24,123 MiB CUDA reports, and no
  server's log shows an allocation failure;
- the pilot ran at stock clocks (bench/g_control.py's `zeroed_problems`);

and Phase M's own: each server's log names its arm's file as the model it loads,
and each MTP server creates its draft context against that file (a baseline
creates none). Recorded, not checked: whether the two baselines' texts are the
same, and the two heads' texts at depths 1 to 3 (the rows' `text_sha256`). Before
them the pilot must be the registered one (its manifest: the h100 prompts of the
registered sha256, Phase A's argv on the #33778 build, the arms ending with
`-mtp1207` on the new file, both files' splits of their registered sha256) and
have run to its end; it keeps nothing from which a decode rate could be derived.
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
import m_report as M  # noqa: E402


def _bench(name: str):
    spec = importlib.util.spec_from_file_location(f"m_control_{name}", ROOT / "bench" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


GC = _bench("g_control")             # the stock-clock check and the pilot's keep rules, Phase G's
HC = _bench("h_control")             # the scrubbed log's reading, Phase H's

ARMS = M.ARMS
ATTEMPTS = GC.ATTEMPTS
TIMEOUT_S = GC.TIMEOUT_S
MARGIN_MIB = GC.MARGIN_MIB
CUDA_TOTAL_MIB = GC.CUDA_TOTAL_MIB
VERDICT = "m_control.json"
SUB = "m1"
PILOT_PROMPTS = 2                    # the first two prompts of the file
# a Phase M pilot row keeps a hash of its text as well (bench/retest_runner.py's g_pilot_row)
ROW_KEYS = GC.PILOT_ROW_KEYS | {"text_sha256"}


def read_json(p: Path):
    return GC.read_json(p)


def manifest_problem(man, want: dict | None, tree: str | None) -> str | None:
    """Why the pilot's manifest is not the registered pilot, or None."""
    if not isinstance(man, dict):
        return f"{SUB}/manifest.json is missing or not JSON"
    need = {"load_pilot": True, "pilot_set": None, "prompt_set": "h100", "kv": "q8_0", "ctx": str(D.CTX),
            "resume": True, "think": "on", "log_args": ["-lv", "4"], "common_args": list(A.COMMON),
            "arms": {a: D.flags_of(a) for a in ARMS}, "arm_env": {}, "repeats": 1, "order_mode": "cyclic",
            "max_tokens": 512, "cache_prompt": "off", "concurrency": 1,
            "prompt_file_sha256": M.registered_prompt_sha(), "bin_suffix": f"-{H.ALT}",
            "arm_build": {a: H.ALT for a in ARMS},
            "build_record": {"path": H.HB.RECORD_REL, "sha256": M.registered_record_sha()},
            "build_expect": want, "build_tree": tree, "model_suffix": D.MODEL_SUFFIX,
            "arm_target": {a: M.arm_file(man, a) for a in ARMS}}
    bad = sorted(k for k, v in need.items() if man.get(k) != v)
    if "stream" in man:
        bad.append("stream")
    if bad:
        return f"{SUB}/manifest.json is not the registered pilot: {bad}"
    return None


def control(pilot: Path) -> dict:
    """The control's verdict and what it read, as m_control.json holds it."""
    why: list[str] = []
    env = D.read_text(pilot / "env.txt") or ""
    git = re.search(r"^git: ([0-9a-f]{40}) (\d+) modified tracked files$", env, re.M)
    if not re.search(r"^pilot: load-m1 ", env, re.M):
        why.append("env.txt does not record a Phase M load pilot (pilot: load-m1)")
    if not git:
        why.append("env.txt records no commit")
    new = M.registered_new_file()
    if new is None or not re.search(rf"^new model file: {re.escape(new[0])} sha256 {new[1]} \({new[2]} bytes\)$",
                                    env, re.M) or not re.search(r"^model check: checked: 4 files, 3 distinct", env, re.M):
        why.append("env.txt does not record both model files hashed against their registered sha256")
    if not (pilot / "RUN_COMPLETE").exists():
        why.append("the driver did not write RUN_COMPLETE")
    if (pilot / "STOPPED.txt").exists():
        why.append(f"the pilot was stopped: {(D.read_text(pilot / 'STOPPED.txt') or '').strip()}")
    sub = pilot / SUB
    for f, what in (("LOAD_STOPPED.json", "four attempts of a request crashed, a load failure among them"),
                    ("HANG.json", "a request went unanswered within the load pilot's 900 s (the runner's "
                                  "limit under BENCH_LOAD_PILOT=on; the run's is 120 s) while its server was alive"),
                    ("DRIVER_GONE.json", "the runner found its driver gone"),
                    ("CRASH_GATE_FAILED", "the zeroed check failed after a crash")):
        if (sub / f).exists():
            why.append(f"the pilot stopped: {what} ({f})")
    if not ((sub / "RUN_COMPLETE.json").exists() or (sub / "RUN_FAILED.json").exists()):
        why.append(f"the runner wrote neither {SUB}/RUN_COMPLETE.json nor {SUB}/RUN_FAILED.json")
    builds, bwhy = M.read_builds()
    want = H.expected(builds) if builds is not None else None
    tree = builds[H.ALT].get("tree") if builds is not None else None
    if builds is None:
        why.append(bwhy)
    man = read_json(sub / "manifest.json")
    p = manifest_problem(man, want, tree)
    if p:
        why.append(p)
    man = man if isinstance(man, dict) else {}
    why += M.model_problems(man, f"{SUB}/manifest.json:")
    if want is not None and man.get("server_lib_sha256") != {b: want[b]["lib_sha256"] for b in H.BUILDS}:
        why.append(f"{SUB}/manifest.json: the libraries beside the two binaries are not the record's")
    order, _ = H.prompt_meta()
    tags = order[:PILOT_PROMPTS]
    records = {}
    for arm in ARMS:
        r = read_json(sub / f"{arm}__rep0.json")
        if isinstance(r, dict):
            records[arm] = r
    mapped0 = next((D.mapped_sig(s) for r in records.values() for s in r.get("servers") or []
                    if "error" not in D.mapped_sig(s)), None)
    if records:
        why += GC.zeroed_problems(pilot, man, list(records.values()))
    counts, excepted, texts = {}, [], {}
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
        f = M.arm_file(man, arm)
        for k, s in servers.items():
            ident = s.get("server_identity") or {}
            got = ident.get("commit") or ""
            if any(x.get("server_instance") == k for x in rows):
                # each server that answered: the run's checks of a counted request's server, its file's among them
                p = M.server_problem(s, arm, man, want, mapped0)
                if p:
                    why.append(f"{arm} instance {k}: {p}")
            else:
                if got and want is not None and not want[H.ALT]["commit"].startswith(got):
                    why.append(f"{arm} instance {k}: its server log names commit {got!r}, not the {H.ALT} build's")
                # every server that loaded a model names its arm's file, answered or not
                if ident.get("model_path") and not M.same_path(ident["model_path"], f):
                    why.append(f"{arm} instance {k}: its server log names the model {ident['model_path']!r}, not "
                               f"its arm's file {f!r}")
                draft = ident.get("mtp_draft_model")
                if ident.get("model_path") and D.is_mtp(arm) and not M.same_path(draft, f):
                    why.append(f"{arm} instance {k}: its log creates the MTP draft context against {draft!r}, not "
                               f"its arm's file {f!r}")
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
            texts[(arm, t)] = x.get("text_sha256")
        counts[arm] = {"answered": len(rows), "crashes": [{"tag": c.get("tag"), "attempt": c.get("attempt"),
                                                            "class": c.get("class"), "error": c.get("error")}
                                                           for c in crashed],
                       "reached_512": sum(1 for x in rows if x.get("predicted_n") == 512),
                       "peak_mib": peak, "instances": len(servers)}
    same = {}
    for x, y, label in [(M.NEW_BASE, M.OLD_BASE, "baselines"),
                        *((M.NEW[n], M.OLD[n], f"depth {n}") for n in M.HEAD_DEPTHS)]:
        same[label] = {t: (texts.get((x, t)) == texts.get((y, t)) if texts.get((x, t)) and texts.get((y, t))
                           else None) for t in tags}
    return {"verdict": "fail" if why else "pass", "reasons": why, "pilot": pilot.name,
            "commit": git.group(1) if git else None, "modified": int(git.group(2)) if git else None,
            "counts": counts, "excepted": excepted, "same_text": same}


def main(argv: list[str]) -> int:
    if argv[:1] == ["--require"]:
        if len(argv) != 4 or argv[2] != "--commit":
            print("usage: m_control.py --require PILOT_DIR --commit SHA")
            return 2
        pilot, sha = Path(argv[1]), argv[3]
        now, saved = control(pilot), read_json(pilot / VERDICT)
        why = []
        if saved is None:
            why.append(f"{pilot.name} has no {VERDICT}: run bench/m_control.py on it")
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
        print("usage: m_control.py PILOT_DIR | --require PILOT_DIR --commit SHA")
        return 2
    pilot = Path(argv[0])
    v = control(pilot)
    (pilot / VERDICT).write_text(json.dumps(v, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Phase M load pilot and its control, {pilot.name}: {v['verdict']}")
    for arm, c in v["counts"].items():
        print(f"- {arm}: {c['answered']} requests answered on {c['instances']} servers, {c['reached_512']} reaching "
              f"512 tokens; peak {c['peak_mib']} MiB; crashes "
              f"{[(x['tag'], x['attempt'], x['class'], x['error']) for x in c['crashes']] or 'none'}")
    for x in v["excepted"]:
        print(f"- {x['arm']} {x['tag']}: four attempts, all P or O crashes: {x['attempts']}")
    for label, by in v["same_text"].items():
        print(f"- the same text, {label} (recorded, not checked): "
              + ", ".join(f"{t} {'yes' if s else 'no' if s is False else 'not both answered'}" for t, s in by.items()))
    for r in v["reasons"]:
        print(f"- fails: {r}")
    return 0 if v["verdict"] == "pass" else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
