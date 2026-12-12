"""Phase J's load pilot and its control, read from the pilot's records.

    python3 bench/j_control.py results/pilot/jload_<stamp>
        reads the pilot, writes j_control.json and pp.json beside it, exits 0 when
        it passes; pp.json, {arm: {level: [prompt seconds, ...]}}, holds the prompt
        times the limits are checked against
    python3 bench/j_control.py --require results/pilot/jload_<stamp> --commit <sha> --ctx N
        what bench/run_d.sh runs before D_RUN=j1: the control read again from the
        records, the same as j_control.json, passing, from a pilot at -c N that ran
        with no tracked file modified on <sha> (HEAD), or on an ancestor of it whose
        tree differs in PREREGISTRATION.md alone (analysis/g_report.py's
        `pilot_commit_problems`), and the addendum's limits as its prompt times need
        them
    python3 bench/j_control.py --fallback <sha> results/pilot/jload_<stamp> ...
        what bench/run_d.sh runs under an addendum's `J_FALLBACK=106496`: of the
        pilots named, the newest at -c 114688 failed the memory margin and no other
        check, and ran with no tracked file modified on <sha> or on an ancestor whose
        tree differs in PREREGISTRATION.md alone

PREREGISTRATION.md, Phase J, "Load pilot". The pilot (bench/run_d.sh
D_PILOT=load-j1) starts each of the six arms once with the run's argv, with both
clock offsets at 0, warms it up and sends b1 at 65,536, b1 and c1 at the top
level and b1 at 65,536 again; a request gets up to four attempts and 900 s. The
checks:

- what Phase G's control confirmed (bench/g_control.py): every request answered
  within four attempts, or four P or O crashes without stopping the pilot; every
  arm answered at each level; the prompt tokens the manifest's, the second
  request at 65,536 included (no reuse); n_ubatch, n_ctx_seq and K (f16) on each
  server that answered; no `Drafts may degrade` line; the batch starts computed
  from the manifest; the memory margin (every arm's peak at least 512 MiB under
  the 24,123 MiB CUDA reports, no allocation failure in any server's log); stock
  clocks;
- what Phase H's confirmed of the build: each server's commit and the libraries'
  sha256, the MTP arms' logged n_max, n_min, p_min and backend_sampling, a
  baseline that drafts nothing;
- what Phase M's confirmed of the files: each server's log names its arm's file
  and each MTP server creates its draft context against it, a baseline none;
- what Phase I's confirmed of each streamed request (read to its end within the
  "Rules"), and that a window's end can be placed at every length from 32 tokens
  to the response's own (the row's `j_unplaced`, empty).

Before them the pilot must be the registered one (its manifest: Phase G's long
prompts at 65,536 and the top level of the registered manifest, Phase G's argv
on the #33778 build, each arm on its file, five arms streamed) and have run to
its end; it keeps nothing from which a decode rate could be derived. Recorded,
not checked: whether the two depth-1 arms' texts, and the two depth-2 arms',
are the same.
"""
from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import d_report as D  # noqa: E402
import g_report as G  # noqa: E402
import h_report as H  # noqa: E402
import j_report as J  # noqa: E402


def _bench(name: str):
    spec = importlib.util.spec_from_file_location(f"j_control_{name}", ROOT / "bench" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


GC = _bench("g_control")             # the stock-clock check, the keep rules and the batch starts, Phase G's
HC = _bench("h_control")             # the scrubbed log's reading, Phase H's

ARMS = J.ARMS
ATTEMPTS = GC.ATTEMPTS
TIMEOUT_S = GC.TIMEOUT_S
MARGIN_MIB = GC.MARGIN_MIB
CUDA_TOTAL_MIB = GC.CUDA_TOTAL_MIB
VERDICT = "j_control.json"
PP = "pp.json"
SUB = "j1"
FAILED_CTX = "114688"                # the context whose pilot, failing the margin alone, lets the fallback run
# what a pilot row may keep: Phase G's keys, Phase I's stream counts and outcomes, the text's hash and
# the window lengths whose end could not be placed (bench/retest_runner.py's g_pilot_row), nothing timed
STREAM_KEYS = frozenset(("streamed", "stream_ok", "stream_answered", "stream_error", "stream_problems",
                         "chunks_timed", "chunks_untimed", "tokens_without_chunk", "n_steps", "text_sha256",
                         "windows"))
ROW_KEYS = GC.PILOT_ROW_KEYS | STREAM_KEYS | {"j_unplaced"}
# a reason of the memory margin: the peak against CUDA's total, an allocation failure
MARGIN = re.compile(r"MiB, not at least \d+ MiB under|allocation failure, a failed memory margin")


def read_json(p: Path):
    return GC.read_json(p)


def pilot_tags(top: int) -> list[str]:
    """The pilot's list in its order (BENCH_PILOT_SET=j1)."""
    return [f"g_b1_{J.MID}", f"g_b1_{top}", f"g_c1_{top}", f"g_b1_{J.MID}_r2"]


def manifest_problem(man, want: dict | None, tree: str | None, reg: dict) -> str | None:
    """Why the pilot's manifest is not the registered pilot, or None."""
    if not isinstance(man, dict):
        return f"{SUB}/manifest.json is missing or not JSON"
    ctx = str(man.get("ctx"))
    if ctx not in J.TOPS:
        return f"{SUB}/manifest.json is not the registered pilot: its -c is {man.get('ctx')!r}"
    need = {"load_pilot": True, "pilot_set": "j1", "prompt_set": "longctx", "kv": "f16", "resume": True,
            "think": "on", "log_args": ["-lv", "4"], "common_args": G.ARGV.g1_argv(list(J.A.COMMON), ctx),
            "arms": {a: D.flags_of(a) for a in ARMS}, "arm_env": {}, "repeats": 1, "order_mode": "cyclic",
            "max_tokens": 512, "cache_prompt": "off", "concurrency": 1, "logprobs": False,
            "prompt_manifest_sha256": reg["manifest"].get(ctx), "bin_suffix": f"-{H.ALT}",
            "arm_build": {a: H.ALT for a in ARMS},
            "build_record": {"path": H.HB.RECORD_REL, "sha256": reg.get("record")},
            "build_expect": want, "build_tree": tree, "model_suffix": D.MODEL_SUFFIX,
            "arm_target": {a: J.arm_file(man, a) for a in ARMS}, "stream": True,
            "nostream_suffix": D.NOSTREAM_SUFFIX, "arm_streamed": {a: a != J.NOSTREAM for a in ARMS},
            "request_body": J.REQUEST_BODY}
    bad = sorted(k for k, v in need.items() if man.get(k) != v)
    if "prompt_file" in man:
        bad.append("prompt_file")
    if bad:
        return f"{SUB}/manifest.json is not the registered pilot: {bad}"
    return None


def stream_problems(arm: str, row: dict) -> list[str]:
    """A pilot row's stream: streamed as its arm says, read to its end within the rules, and a
    window's end placeable at every length from 32 tokens to the response's own."""
    t = row.get("tag")
    if arm == J.NOSTREAM:
        if row.get("streamed") is not False:
            return [f"{arm} {t}: a request of the non-streamed arm was streamed"]
        return []
    why = []
    if row.get("streamed") is not True:
        return [f"{arm} {t}: a request of a streamed arm was not streamed"]
    if row.get("stream_answered") is not True:
        why.append(f"{arm} {t}: its stream was not answered ({row.get('stream_error')})")
    if row.get("stream_problems") != [] or row.get("stream_ok") is not True:
        why.append(f"{arm} {t}: its stream breaks the registration's rules: {row.get('stream_problems')}")
    if row.get("j_unplaced") != []:
        un = row.get("j_unplaced")
        why.append(f"{arm} {t}: a window's end cannot be placed at "
                   + (f"{len(un)} lengths from 32 tokens to its own (first {un[0]})" if un else "any length, "
                      "its stream not recorded"))
    return why


def control(pilot: Path) -> dict:
    """The control's verdict and what it read, as j_control.json holds it; `margin` holds the
    reasons that are the memory margin's."""
    why: list[str] = []
    reg = J.registered()
    env = D.read_text(pilot / "env.txt") or ""
    git = re.search(r"^git: ([0-9a-f]{40}) (\d+) modified tracked files$", env, re.M)
    if not re.search(r"^pilot: load-j1 ", env, re.M):
        why.append("env.txt does not record a Phase J load pilot (pilot: load-j1)")
    if not git:
        why.append("env.txt records no commit")
    new = reg["files"].get("new")
    if new is None or not re.search(rf"^new model file: {re.escape(new[0])} sha256 {new[1]} \({new[2]} bytes\)$",
                                    env, re.M) or not re.search(r"^model check: checked: 4 files, 3 distinct", env, re.M):
        why.append("env.txt does not record the three model files hashed against their registered sha256")
    if not (pilot / "RUN_COMPLETE").exists():
        why.append("the driver did not write RUN_COMPLETE")
    if (pilot / "STOPPED.txt").exists():
        why.append(f"the pilot was stopped: {(D.read_text(pilot / 'STOPPED.txt') or '').strip()}")
    sub = pilot / SUB
    for f, what in (("LOAD_STOPPED.json", "four attempts of a request crashed, a load failure among them"),
                    ("HANG.json", "a request went unanswered within the load pilot's 900 s while its server was alive"),
                    ("DRIVER_GONE.json", "the runner found its driver gone"),
                    ("CRASH_GATE_FAILED", "the zeroed check failed after a crash")):
        if (sub / f).exists():
            why.append(f"the pilot stopped: {what} ({f})")
    if not ((sub / "RUN_COMPLETE.json").exists() or (sub / "RUN_FAILED.json").exists()):
        why.append(f"the runner wrote neither {SUB}/RUN_COMPLETE.json nor {SUB}/RUN_FAILED.json")
    builds, bwhy = J.read_builds(reg)
    want = H.expected(builds) if builds is not None else None
    tree = builds[H.ALT].get("tree") if builds is not None else None
    if builds is None:
        why.append(bwhy)
    man = read_json(sub / "manifest.json")
    p = manifest_problem(man, want, tree, reg)
    if p:
        why.append(p)
    man = man if isinstance(man, dict) else {}
    why += J.model_problems(man, f"{SUB}/manifest.json:", reg)
    if want is not None and man.get("server_lib_sha256") != {b: want[b]["lib_sha256"] for b in H.BUILDS}:
        why.append(f"{SUB}/manifest.json: the libraries beside the two binaries are not the record's")
    ctx = str(man.get("ctx"))
    ctx = ctx if ctx in J.TOPS else FAILED_CTX
    top = J.TOPS[ctx]
    tags = pilot_tags(top)
    _, meta = J.prompt_meta(ctx)
    jman = J.read_manifest(ctx)
    sm = jman["server_model"]
    n_ubatch = int(sm["n_ubatch"])
    starts_of = {(x["doc"], x["length"]): (int(x["n_tokens"]["on"]), int(x["user_start"]["on"]))
                 for x in jman["prompts"]}
    records = {}
    for arm in ARMS:
        r = read_json(sub / f"{arm}__rep0.json")
        if isinstance(r, dict):
            records[arm] = r
    mapped0 = next((D.mapped_sig(s) for r in records.values() for s in r.get("servers") or []
                    if "error" not in D.mapped_sig(s)), None)
    if records:
        why += GC.zeroed_problems(pilot, man, list(records.values()))
    margin: list[str] = []
    counts, excepted, texts, pp = {}, [], {}, {}
    for arm in ARMS:
        r = records.get(arm)
        if r is None:
            why.append(f"{arm}: no record")
            continue
        rows = r.get("rows") or []
        crashed = r.get("crashed") if isinstance(r.get("crashed"), list) else []
        servers = {s.get("instance"): s for s in r.get("servers") or []}
        lost = sorted({str(x.get("server_instance")) for x in rows if x.get("server_instance") not in servers})
        if lost:
            why.append(f"{arm}: requests answered by server instance {', '.join(lost)}, which the record does not list")
        f = J.arm_file(man, arm)
        for k, s in servers.items():
            ident = s.get("server_identity") or {}
            got = ident.get("commit") or ""
            if any(x.get("server_instance") == k for x in rows):
                # each server that answered: the run's checks of a counted request's server
                p = J.server_problem(s, arm, man, want, mapped0, ctx, n_ubatch)
                if p:
                    why.append(f"{arm} instance {k}: {p}")
                continue
            if got and want is not None and not want[H.ALT]["commit"].startswith(got):
                why.append(f"{arm} instance {k}: its server log names commit {got!r}, not the {H.ALT} build's")
            # every server that loaded a model names its arm's file, answered or not
            if ident.get("model_path") and not J.M.same_path(ident["model_path"], f):
                why.append(f"{arm} instance {k}: its server log names the model {ident['model_path']!r}, not its "
                           f"arm's file {f!r}")
            draft = ident.get("mtp_draft_model")
            if ident.get("model_path") and D.is_mtp(arm) and not J.M.same_path(draft, f):
                why.append(f"{arm} instance {k}: its log creates the MTP draft context against {draft!r}, not its "
                           f"arm's file {f!r}")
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
            for x in HC.log_problems(arm, k, text):
                why.append(x)
                if MARGIN.search(x):
                    margin.append(x)
            totals += [int(x) for x in GC.CUDA_TOTAL.findall(text)]
        if any(c.get("alloc_failure") for c in crashed):
            x = f"{arm}: a crash with an allocation failure, a failed memory margin"
            why.append(x)
            margin.append(x)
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
                x = f"{arm}: peak {peak} MiB, not at least {MARGIN_MIB} MiB under the {totals[0]} MiB CUDA reports"
                why.append(x)
                margin.append(x)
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
            m = meta.get(GC.base_tag(str(t)))
            if t not in tags or m is None:
                why.append(f"{arm}: {t} is not a request of the pilot's list")
                continue
            n, us = starts_of[(m["doc_id"], m["level"])]
            if x.get("prompt_n") != n or x.get("usage_prompt_tokens") != n:
                why.append(f"{arm} {t}: prompt_n {x.get('prompt_n')} and usage.prompt_tokens "
                           f"{x.get('usage_prompt_tokens')}, not the manifest's {n}")
            exp = GC.expected_starts(n, us, sm)
            if x.get("batch_starts") != exp:
                why.append(f"{arm} {t}: batch starts {x.get('batch_starts')}, not {exp}")
            if x.get("degrade_lines") != 0:
                why.append(f"{arm} {t}: `{GC.DEGRADE}` lines inside it: {x.get('degrade_lines')}")
            kept = sorted(k for k in x if k not in ROW_KEYS)
            if kept:
                why.append(f"{arm} {t}: the row keeps {kept}")
            why += stream_problems(arm, x)
            texts[(arm, t)] = x.get("text_sha256")
        levels = {meta[GC.base_tag(str(x.get("tag")))]["level"] for x in rows if GC.base_tag(str(x.get("tag"))) in meta}
        for lv in (J.MID, top):
            if lv not in levels:
                why.append(f"{arm}: no request answered at {lv:,}")
        pp[arm] = {str(lv): [x["prompt_ms"] / 1000 for x in rows
                             if GC.base_tag(str(x.get("tag"))) in meta
                             and meta[GC.base_tag(str(x["tag"]))]["level"] == lv
                             and isinstance(x.get("prompt_ms"), (int, float))] for lv in (J.MID, top)}
        counts[arm] = {"answered": len(rows), "crashes": [{"tag": c.get("tag"), "attempt": c.get("attempt"),
                                                            "class": c.get("class"), "error": c.get("error")}
                                                           for c in crashed],
                       "reached_512": sum(1 for x in rows if x.get("predicted_n") == 512),
                       "peak_mib": peak, "instances": len(servers)}
    same = {}
    for x, y, label in ((J.O1, J.NEW[1], "depth 1, the two files"), (J.NEW[2], J.NOSTREAM, "depth 2, streamed or not")):
        same[label] = {t: (texts.get((x, t)) == texts.get((y, t)) if texts.get((x, t)) and texts.get((y, t))
                           else None) for t in tags}
    return {"verdict": "fail" if why else "pass", "reasons": why, "margin": margin, "pilot": pilot.name,
            "commit": git.group(1) if git else None, "modified": int(git.group(2)) if git else None,
            "ctx": str(man.get("ctx")), "counts": counts, "excepted": excepted, "same_text": same, "pp": pp}


def limit_problems(v: dict, reg: dict, ctx: str) -> list[str]:
    """The addendum's limits against the pilot's prompt times (registration, "The pilot's
    addendum"): a level whose longest prompt time exceeds a third of its limit in the hang's item
    takes a new limit, at least three times that prompt time and whole minutes, given with the
    other level's on one `J_REQUEST_LIMITS` line; otherwise the addendum gives none."""
    if reg.get("hang") is None or ctx not in J.TOPS:
        return ["Phase J's section gives no hang limits"]
    top = J.TOPS[ctx]
    item = {J.MID: reg["hang"][0], top: reg["hang"][1]}
    longest = {lv: max([s for a in v.get("pp", {}).values() for s in a.get(str(lv), [])], default=0.0)
               for lv in (J.MID, top)}
    over = {lv for lv in item if longest[lv] > item[lv] / 3}
    given = reg["limits"] if reg.get("addendum_limits") and reg.get("ctx") == ctx else None
    if not over:
        return [] if given is None else [f"the addendum gives `J_REQUEST_LIMITS`, and no level's longest prompt time "
                                         f"({', '.join(f'{lv:,}: {longest[lv]:.1f} s' for lv in item)}) exceeds a "
                                         f"third of its limit"]
    if given is None:
        return [f"the longest prompt time at {', '.join(f'{lv:,}' for lv in sorted(over))} exceeds a third of its "
                f"limit, and the addendum gives no `J_REQUEST_LIMITS`"]
    why = []
    for lv in item:
        if lv in over and not (given[lv] >= 3 * longest[lv] and given[lv] % 60 == 0):
            why.append(f"`J_REQUEST_LIMITS` gives {given[lv]} s at {lv:,}, not whole minutes of at least three times "
                       f"its longest prompt time, {longest[lv]:.1f} s")
        if lv not in over and given[lv] != item[lv]:
            why.append(f"`J_REQUEST_LIMITS` gives {given[lv]} s at {lv:,}, whose limit stays the hang's {item[lv]} s")
    return why


def main(argv: list[str]) -> int:
    if argv[:1] == ["--require"]:
        if len(argv) != 6 or argv[2] != "--commit" or argv[4] != "--ctx":
            print("usage: j_control.py --require PILOT_DIR --commit SHA --ctx N")
            return 2
        pilot, sha, ctx = Path(argv[1]), argv[3], argv[5]
        now, saved = control(pilot), read_json(pilot / VERDICT)
        why = []
        if saved is None:
            why.append(f"{pilot.name} has no {VERDICT}: run bench/j_control.py on it")
        elif saved != now:
            why.append(f"{VERDICT} is not what the records give now")
        if now["verdict"] != "pass":
            why.append("the control fails: " + "; ".join(now["reasons"]))
        why += G.pilot_commit_problems(now["commit"], sha)
        if now["modified"] != 0:
            why.append(f"the pilot ran with {now['modified']} modified tracked files")
        if now["ctx"] != ctx:
            why.append(f"the pilot ran at -c {now['ctx']}, this run at -c {ctx}")
        why += limit_problems(now, J.registered(), ctx)
        if why:
            print("refused: " + "; ".join(why))
            return 1
        print(f"pass {pilot} pilot commit {now['commit']} run commit {sha}")
        return 0
    if argv[:1] == ["--fallback"]:
        if len(argv) < 2:
            print("usage: j_control.py --fallback SHA PILOT_DIR ...")
            return 2
        sha = argv[1]
        at = [Path(p) for p in argv[2:] if str((read_json(Path(p) / SUB / "manifest.json") or {}).get("ctx"))
              == FAILED_CTX]
        if not at:
            print(f"refused: no load pilot at -c {FAILED_CTX}")
            return 1
        pilot = sorted(at)[-1]
        now, saved = control(pilot), read_json(pilot / VERDICT)
        why = []
        if saved != now:
            why.append(f"{pilot.name}: {VERDICT} is missing or not what the records give now")
        if not now["margin"]:
            why.append(f"{pilot.name} did not fail the memory margin")
        other = [x for x in now["reasons"] if x not in now["margin"]]
        if other:
            why.append(f"{pilot.name} failed other checks than the memory margin: {'; '.join(other)}")
        why += G.pilot_commit_problems(now["commit"], sha)
        if now["modified"] != 0:
            why.append(f"{pilot.name} ran with {now['modified']} modified tracked files")
        if why:
            print("refused: " + "; ".join(why))
            return 1
        print(f"pass {pilot} at -c {FAILED_CTX} failed the memory margin alone ({len(now['margin'])} reasons) "
              f"pilot commit {now['commit']}")
        return 0
    if len(argv) != 1:
        print("usage: j_control.py PILOT_DIR | --require PILOT_DIR --commit SHA --ctx N | --fallback SHA PILOT_DIR ...")
        return 2
    pilot = Path(argv[0])
    v = control(pilot)
    (pilot / VERDICT).write_text(json.dumps(v, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (pilot / PP).write_text(json.dumps(v["pp"], indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Phase J load pilot and its control, {pilot.name}: {v['verdict']}")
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
        print(f"- fails{' (the memory margin)' if r in v['margin'] else ''}: {r}")
    print(f"prompt seconds by arm and level: {PP}")
    return 0 if v["verdict"] == "pass" else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
