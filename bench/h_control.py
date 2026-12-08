"""Phase H's load pilot and positive control, read from the pilot's records.

    python3 bench/h_control.py results/pilot/hload_<stamp>
        reads the pilot, writes h_control.json beside it, exits 0 when it passes
    python3 bench/h_control.py --require results/pilot/hload_<stamp> --commit <sha>
        what bench/run_d.sh runs before D_RUN=h1: the control read again from the
        records, the same as h_control.json, passing, from a pilot that ran with
        no tracked file modified on <sha> (HEAD), or on an ancestor of it whose
        tree differs in PREREGISTRATION.md alone (analysis/g_report.py's
        `pilot_commit_problems`, the rule bench/g_control.py --require applies)

PREREGISTRATION.md, Phase H, "Load pilot". The pilot (bench/run_d.sh
D_PILOT=load-h1) starts each of the six arms once with the run's argv, with both
clock offsets at 0, warms it up and sends the first two prompts of
bench/prompts/h_prompts.jsonl. The registered checks:

- each server's log names its own build's commit (bench/h_builds.py's record);
- each build's libraries have its record's sha256: the manifest's map by build
  and every server's;
- each MTP arm logs `n_max=<depth>, n_min=1, p_min=0.00` and
  `backend_sampling=1`, and each baseline drafted nothing (no row drafted, no
  speculation line in its log);
- every arm's peak is at least 512 MiB under the 24,123 MiB CUDA reports, and
  no server's log shows an allocation failure;
- the pilot ran at stock clocks, as bench/g_control.py checks it
  (`zeroed_problems`: offsets.txt, env.txt, the manifest and every record).

Before them the pilot must be the registered one and have run to its end: its
manifest (the h100 prompts of the registered sha256, Phase A's argv, both builds
from the registered record), RUN_COMPLETE, no stop of the runner, and on every
server that answered the checks analysis/h_report.py makes of a counted
request's server. Read as Phase G's pilot was: every arm answers both prompts
within four attempts, except one whose four attempts all ended in P or O
crashes; and it keeps nothing from which a decode rate could be derived (the
rows' keys and the scrubbed logs, as bench/g_control.py reads them).
Described, not checked: each crash's class and error and the responses that
reach 512 tokens.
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


def _bench(name: str):
    spec = importlib.util.spec_from_file_location(f"h_control_{name}", ROOT / "bench" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


GC = _bench("g_control")             # the stock-clock check and the pilot's keep rules, Phase G's

ARMS = H.ARMS
ATTEMPTS = GC.ATTEMPTS
TIMEOUT_S = GC.TIMEOUT_S
MARGIN_MIB = GC.MARGIN_MIB
CUDA_TOTAL_MIB = GC.CUDA_TOTAL_MIB
VERDICT = "h_control.json"
SUB = "h1"
PILOT_PROMPTS = 2                    # the first two prompts of the file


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
            "prompt_file_sha256": H.registered_prompt_sha(), "bin_suffix": f"-{H.ALT}",
            "arm_build": {a: D.build_of(a) for a in ARMS},
            "build_record": {"path": H.HB.RECORD_REL, "sha256": H.registered_record_sha()},
            "build_expect": want, "build_tree": tree}
    bad = {k: man.get(k) for k, v in need.items() if man.get(k) != v}
    if bad:
        return f"{SUB}/manifest.json is not the registered pilot: {sorted(bad)}"
    return None


def log_problems(arm: str, k, text: str) -> list[str]:
    """A pilot server's log: no allocation failure, no `Drafts may degrade`, and
    scrubbed of every time (bench/g_control.py's reading)."""
    why = []
    if GC.ALLOC_FAIL.search(text):
        why.append(f"{arm} instance {k}: its log shows an allocation failure, a failed memory margin")
    if GC.DEGRADE in text:
        why.append(f"{arm} instance {k}: its log shows `{GC.DEGRADE}`")
    lines = text.splitlines()
    first = next((i for i, x in enumerate(lines) if GC.FIRST_REQUEST.search(x)), len(lines))
    timing = [x for i, x in enumerate(lines) if GC.TIMING_ANY.search(x)
              or (i >= first and GC.TIMING_LATER.search(x) and not GC.GRAPHS_REUSED.search(x))]
    if GC.SCRUBBED not in text:
        why.append(f"{arm} instance {k}: its log was not scrubbed")
    if timing:
        why.append(f"{arm} instance {k}: its log keeps a timing line ({timing[0].strip()[:80]!r})")
    if any(GC.LINE_STAMP.match(x) for x in lines[first:]):
        why.append(f"{arm} instance {k}: its log keeps the time stamps of lines after the first request")
    return why


def control(pilot: Path) -> dict:
    """The control's verdict and what it read, as h_control.json holds it."""
    why: list[str] = []
    env = D.read_text(pilot / "env.txt") or ""
    git = re.search(r"^git: ([0-9a-f]{40}) (\d+) modified tracked files$", env, re.M)
    if not re.search(r"^pilot: load-h1 ", env, re.M):
        why.append("env.txt does not record a Phase H load pilot (pilot: load-h1)")
    if not git:
        why.append("env.txt records no commit")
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
    builds, bwhy = H.read_builds()
    want = H.expected(builds) if builds is not None else None
    tree = builds[H.ALT].get("tree") if builds is not None else None
    if builds is None:
        why.append(bwhy)
    man = read_json(sub / "manifest.json")
    p = manifest_problem(man, want, tree)
    if p:
        why.append(p)
    man = man if isinstance(man, dict) else {}
    # each build's libraries, as the runner hashed them before the first server
    if want is not None and man.get("server_lib_sha256") != {b: want[b]["lib_sha256"] for b in H.BUILDS}:
        why.append(f"{SUB}/manifest.json: the libraries beside the two binaries are not the record's")
    order, _ = H.prompt_meta()
    tags = order[:PILOT_PROMPTS]
    records = {}
    for arm in ARMS:
        r = read_json(sub / f"{arm}__rep0.json")
        if isinstance(r, dict):
            records[arm] = r
    mapped0 = {b: next((D.mapped_sig(s) for a, r in records.items() if D.build_of(a) == b
                        for s in r.get("servers") or [] if "error" not in D.mapped_sig(s)), None) for b in H.BUILDS}
    if records:
        why += GC.zeroed_problems(pilot, man, list(records.values()))
    counts, excepted = {}, []
    for arm in ARMS:
        r = records.get(arm)
        if r is None:
            why.append(f"{arm}: no record")
            continue
        b = D.build_of(arm)
        rows = r.get("rows") or []
        crashed = r.get("crashed") if isinstance(r.get("crashed"), list) else []
        servers = {s.get("instance"): s for s in r.get("servers") or []}
        # as Phase G's pilot: an arm that answered nothing has shown none of the checks
        if not rows:
            why.append(f"{arm}: answered no request, so its server's checks were never made")
        # a request answered by a server the record does not list was answered by a server never checked
        lost = sorted({str(x.get("server_instance")) for x in rows if x.get("server_instance") not in servers})
        if lost:
            why.append(f"{arm}: requests answered by server instance {', '.join(lost)}, which the record does not list")
        for k, s in servers.items():
            got = (s.get("server_identity") or {}).get("commit") or ""
            if any(x.get("server_instance") == k for x in rows):
                # each server that answered: the run's checks of a counted request's server
                p = H.server_problem(s, arm, man, want, mapped0[b])
                if p:
                    why.append(f"{arm} instance {k}: {p}")
            elif got and want is not None and not want[b]["commit"].startswith(got):
                why.append(f"{arm} instance {k}: its server log names commit {got!r}, not the {b} build's")
            # every server, answered or not: the parameters its log shows, and a baseline's no speculation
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
            why += log_problems(arm, k, text)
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
            kept = sorted(k for k in x if k not in GC.PILOT_ROW_KEYS)
            if kept:
                why.append(f"{arm} {t}: the row keeps {kept}")
        counts[arm] = {"answered": len(rows), "crashes": [{"tag": c.get("tag"), "attempt": c.get("attempt"),
                                                            "class": c.get("class"), "error": c.get("error")}
                                                           for c in crashed],
                       "reached_512": sum(1 for x in rows if x.get("predicted_n") == 512),
                       "peak_mib": peak, "instances": len(servers)}
    return {"verdict": "fail" if why else "pass", "reasons": why, "pilot": pilot.name,
            "commit": git.group(1) if git else None, "modified": int(git.group(2)) if git else None,
            "counts": counts, "excepted": excepted}


def main(argv: list[str]) -> int:
    if argv[:1] == ["--require"]:
        if len(argv) != 4 or argv[2] != "--commit":
            print("usage: h_control.py --require PILOT_DIR --commit SHA")
            return 2
        pilot, sha = Path(argv[1]), argv[3]
        now, saved = control(pilot), read_json(pilot / VERDICT)
        why = []
        if saved is None:
            why.append(f"{pilot.name} has no {VERDICT}: run bench/h_control.py on it")
        elif saved != now:
            why.append(f"{VERDICT} is not what the records give now")
        if now["verdict"] != "pass":
            why.append("the control fails: " + "; ".join(now["reasons"]))
        # the pilot's addendum is committed after it: its commit may be an
        # ancestor whose tree differs in PREREGISTRATION.md alone
        why += G.pilot_commit_problems(now["commit"], sha)
        if now["modified"] != 0:
            why.append(f"the pilot ran with {now['modified']} modified tracked files")
        if why:
            print("refused: " + "; ".join(why))
            return 1
        print(f"pass {pilot} pilot commit {now['commit']} run commit {sha}")
        return 0
    if len(argv) != 1:
        print("usage: h_control.py PILOT_DIR | --require PILOT_DIR --commit SHA")
        return 2
    pilot = Path(argv[0])
    v = control(pilot)
    (pilot / VERDICT).write_text(json.dumps(v, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Phase H load pilot and positive control, {pilot.name}: {v['verdict']}")
    for arm, c in v["counts"].items():
        print(f"- {arm}: {c['answered']} requests answered on {c['instances']} servers, {c['reached_512']} reaching "
              f"512 tokens; peak {c['peak_mib']} MiB; crashes "
              f"{[(x['tag'], x['attempt'], x['class'], x['error']) for x in c['crashes']] or 'none'}")
    for x in v["excepted"]:
        print(f"- {x['arm']} {x['tag']}: four attempts, all P or O crashes: {x['attempts']}")
    for r in v["reasons"]:
        print(f"- fails: {r}")
    return 0 if v["verdict"] == "pass" else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
