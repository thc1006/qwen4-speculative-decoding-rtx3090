"""Phase R's load pilot, read from the pilot's records (bench/R_HARNESS.md, "The load pilot's control").

    python3 bench/r_control.py results/pilot/rload_<stamp>
        reads the pilot, writes r_control.json beside it, exits 0 when it passes
    python3 bench/r_control.py --require results/pilot/rload_<stamp> --commit <sha>
        what bench/run_d.sh runs before D_RUN=r1: the control read again from the records, the same as
        r_control.json, passing, from a pilot that ran with no tracked file modified on <sha> (HEAD), or
        on an ancestor of it whose tree differs in PREREGISTRATION.md alone (analysis/g_report.py's
        `pilot_commit_problems`), and no other load pilot beside it that ends the phase (`history`)
    python3 bench/r_control.py --may-pilot results/pilot
        what runs before D_PILOT=load-r1: exit 0 where the load pilots there leave room for another

PREREGISTRATION.md, Phase R, "Load pilot". The pilot (bench/run_d.sh D_PILOT=load-r1) starts each of the
twelve arms once with the run's argv and request bodies, with both clock offsets at 0, warms it up and sends
the first two prompts, and each MTP arm at two and four in flight the further prompts bench/r_plan.py names,
for crashes only. The checks are Phase P's load pilot's (bench/p_control.py), with these:

- Each server's checks are analysis/h_report.py's, read for the arm's name without its condition suffix, which
  gives its depth and its file, so a depth-1 arm's argv and logged `n_max` are 1; then the file checks
  analysis/n_report.py makes (its own `server_problem` holds no old-file and no depth-1 arm), made here against
  the arm's file: an old-file arm's the manifest's `target`, every other arm's its `alt_target`. The two files
  share a name, so only a full path says which one a log names, and the manifest's two files are each held to
  their registered path and sha256.
- Over its first two prompts each MTP arm accepts at least its own file's and depth's floor, read from the
  section's one sentence and held to analysis/r_predictions.py's `floors`.
- A collapse is listed and does not fail the pilot.
- A crash, at any time, and a hang (a request beyond the registered limit among them) are final. A server
  that does not start is a crash, at any number of slots, as the runner records it.
- The acceptance floor and the memory margin use the one further pilot whatever is said of their cause; any
  other failure uses it unless the pilot's CAUSE.txt calls it a fault of the harness, the build or the files.

The pilot keeps counts, the checks' outcomes and each request's prompt_ms: a row that keeps a key outside
Phase P's pilot row fails the control.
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
import d_report as D  # noqa: E402
import g_report as G  # noqa: E402
import h_report as H  # noqa: E402
import m_report as M  # noqa: E402
import n_builds as NB  # noqa: E402
import n_predictions as NP  # noqa: E402
import n_report as NR  # noqa: E402
import r_plan as RPL  # noqa: E402


def _bench(name: str):
    spec = importlib.util.spec_from_file_location(f"r_control_{name}", ROOT / "bench" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


PC = _bench("p_control")             # Phase P's control: a server at N slots, a row's step counts
GC, HC, IC = PC.GC, PC.HC, PC.IC
R, PP = RPL.R, RPL.PP

ARMS = R.ARMS
KEY = {R.arm(k, c): k for c in R.CONDITIONS for k in R.KEYS}
BUILD = NR.BUILD
VERDICT = "r_control.json"
SUB = "r1"
NOTE = "CAUSE.txt"
PILOT_DIR = re.compile(r"rload_\d{8}_\d{6}")
# the line `--require` prints, as the driver puts it into the run's env.txt
POSITIVE = re.compile(r"^positive control: pass \S*/rload_\d{8}_\d{6} pilot commit ([0-9a-f]{40}) run commit "
                      r"([0-9a-f]{40})$", re.M)
MARGIN_MIB = NP.MARGIN_MIB
CUDA_TOTAL_MIB = NP.CUDA_MIB
KERNEL_LOG_CMD = PC.KERNEL_LOG_CMD
XID_WAIT_S = PC.XID_WAIT_S
PILOT_TIMEOUT_S = PC.PILOT_TIMEOUT_S
FLOOR = re.compile(r"accepts at least its floor, ([0-9.]+) times the same file's and depth's acceptance over the "
                   r"same prompts in runs with thinking on: ([0-9.]+) for the old file at depth 1 \([^)]*\), "
                   r"([0-9.]+) for the new file at depth 1 \([^)]*\) and ([0-9.]+) for the new file at depth 2")
# the pilot's stop files, and whether each is a crash or a hang, which no further pilot may follow
STOPS = (("HANG.json", "a request went unanswered while its server was alive", True),
         ("LOAD_STOPPED.json", "four attempts of a request crashed, a load failure among them", True),
         ("CRASH_GATE_FAILED", "the zeroed check failed after a crash or a hang", True),
         ("DRIVER_GONE.json", "the runner found its driver gone", False),
         ("NO_WARMUP.json", "a measured request was about to reach a server with no completed warm-up", False))
level, thinks = PC.level, PC.thinks


def base(arm: str) -> str:
    """The arm's name without its condition suffix: the name Phase H's and N's server checks read its depth
    and, by `-mtp1207`, its file from."""
    for suffix in R.SUFFIX.values():
        if arm.endswith(suffix):
            return arm[:-len(suffix)]
    return arm


def arm_file(man: dict, arm: str):
    """The file the arm's server loads, as the manifest names it."""
    return man.get("target") if KEY[arm] == "old1" else man.get("alt_target")


def read_json(p: Path):
    return GC.read_json(p)


def section() -> str:
    """Phase R's section, its lines joined."""
    return RPL.section((ROOT / NP.PREREG).read_text(encoding="utf-8"), "Phase R:")


@functools.lru_cache(maxsize=1)
def record_floors() -> dict:
    """analysis/r_predictions.py's floors, by bench/r_plan.py, read once from the records."""
    return RPL.floors()


@functools.lru_cache(maxsize=1)
def pilot_prompts() -> tuple[str, ...]:
    """bench/r_plan.py's further prompts, read once: choosing them reads Phase N's records."""
    return tuple(RPL.pilot())


def got_or_why(what: str, get):
    """(what `get` gives, None), or (None, why not)."""
    try:
        return get(), None
    except (SystemExit, R.Refused, NB.RecordError) as e:
        return None, f"{what} cannot be read: {e}"


def registered_floors() -> tuple[dict | None, str | None]:
    """({arm key: the least share of drafted tokens its MTP arms accept over the first two prompts}, why not):
    the section's one sentence, its numbers those analysis/r_predictions.py gives from the records."""
    text, why = got_or_why("Phase R's section", section)
    if why:
        return None, why
    got = FLOOR.findall(text)
    if len(got) != 1:
        return None, "Phase R's section does not give the pilot's three acceptance floors, once"
    want, why = got_or_why("the floors' records", record_floors)
    if why:
        return None, why
    share, *stated = got[0]
    said = dict(zip(("old1", "new1", "new2"), stated))
    if float(share) != NP.PILOT_ACCEPT_SHARE or said != want:
        return None, (f"Phase R's section gives the floors as {share} times, {said}, analysis/r_predictions.py "
                      f"{NP.PILOT_ACCEPT_SHARE} times, {want}")
    return {k: float(v) for k, v in said.items()}, None


def server_problem(srv: dict, arm: str, man: dict, want: dict | None, mapped0) -> str | None:
    """Why a pilot server fails the run's checks of a counted request's server, or None: its slots at its
    level (Phase P's), then Phase H's checks for the arm's name without its condition suffix, then Phase N's
    of the file, the model and the draft context each named by its full path, and of the architecture. The
    warm-up is the control's own check, slot by slot."""
    sb = man.get("server_bin") if isinstance(man.get("server_bin"), dict) else {}
    one, why = PC.to_level_one(arm, srv, sb.get(BUILD))
    if why:
        return why
    stem, f = base(arm), arm_file(man, arm)
    why = H.server_problem(one, stem, man, want, mapped0)
    if why:
        return why
    ident = one.get("server_identity") or {}
    if not M.same_path(ident.get("model_path"), f):
        return f"its server log names the model {ident.get('model_path')!r}, not its arm's file {f!r}"
    arch = NP.files()["qwen4"]["architecture"]
    if ident.get("arch") != arch:
        return f"its server log names the architecture {ident.get('arch')!r}, not its file's {arch!r}"
    draft = ident.get("mtp_draft_model")
    if D.is_mtp(stem):
        if not M.same_path(draft, f):
            return f"its log creates the MTP draft context against {draft!r}, not its arm's file {f!r}"
    elif draft:
        return f"a baseline whose log creates an MTP draft context, against {draft!r}"
    return None


def manifest_problem(man, want: dict | None, tree: str | None, reg_record: str | None,
                     long_: list[str] | None, first: list[str]) -> str | None:
    """Why the pilot's manifest is not the registered pilot, or None; which files its two targets are is
    `file_problems`'."""
    if not isinstance(man, dict):
        return f"{SUB}/manifest.json is missing or not JSON"
    old, new = man.get("target"), man.get("alt_target")
    need = {"load_pilot": True, "pilot_set": None, "prompt_set": "h100", "think": "on", "log_args": ["-lv", "4"],
            "repeats": 1, "order_mode": "cyclic", "max_tokens": NP.CAP, "cache_prompt": "off", "logprobs": False,
            "concurrency": 1, "prompt_file_sha256": NR.registered_prompt_sha(), "bin_suffix": NB.SUFFIX,
            "arm_build": {a: BUILD for a in ARMS}, "build_record": {"path": NB.RECORD_REL, "sha256": reg_record},
            "build_expect": want, "build_tree": tree, "stream": True, "arm_streamed": {a: True for a in ARMS},
            "request_body": NR.REQUEST_BODY, "ignore_eos": False, "temperature": 0.0, "seed": 42,
            "prompt_tags": first, "client_cpus": NR.CLIENT_CPUS, "model_suffix": NP.SUFFIX4,
            "p_run": True, "r_run": True, "r_sub_blocks": json.loads(json.dumps(R.schedule())),
            "arm_think": {a: thinks(a) for a in ARMS},
            "arm_concurrency": {a: (level(a) if level(a) > 1 else None) for a in ARMS},
            "p_pilot_long": long_, "kernel_log_cmd": KERNEL_LOG_CMD, "xid_wait_s": XID_WAIT_S, "block": None,
            "arm_target": {a: (old if KEY[a] == "old1" else new) for a in ARMS},
            "arms": {a: D.flags_of(base(a)) for a in ARMS}, "only_tags": None,
            "request_limits": {"all": PP.HANG_S}, "request_timeout_s": PILOT_TIMEOUT_S}
    absent = [k for k in ("pilot_set", "only_tags") if k not in man]
    if absent:
        return f"{SUB}/manifest.json does not record {', '.join(absent)}"
    bad = {k: man.get(k) for k, v in need.items() if man.get(k) != v}
    if bad:
        return f"{SUB}/manifest.json is not the registered pilot: {sorted(bad)}"
    for k in ("model2_suffix", "alt_target2", "n_build"):
        if man.get(k) is not None:
            return f"{SUB}/manifest.json names Phase N's second model ({k})"
    return None


def file_problems(man: dict, files: list[tuple]) -> list[str]:
    """Where the manifest's two files are not the registered ones: each arm's `-m` is its file's first split,
    at the registered path, both splits with the registered sha256. `files` is bench/r_plan.py's."""
    reg = {m: (path, sha) for m, path, sha, _ in files}
    why = []
    for what, target, listed, names in (("old", "target", "target_files", ("qwen4-old", "qwen4-old-second")),
                                        ("new", "alt_target", "alt_target_files", ("qwen4", "qwen4-second"))):
        got = man.get(listed)
        got = got if isinstance(got, list) and all(isinstance(x, dict) for x in got) else []
        paths = [x.get("path") for x in got]
        ok = len(got) == len(names) and man.get(target) == paths[0]
        for x, name in zip(got, names):
            path, sha = reg[name]
            parts = Path(path).parts
            ok = ok and isinstance(x.get("path"), str) and Path(x["path"]).parts[-len(parts):] == parts
            ok = ok and x.get("sha256") == sha
        if not ok:
            why.append(f"{SUB}/manifest.json: {target} and {listed} are not the registered {what} file, its two "
                       f"splits at their paths with their sha256")
    return why


def env_problems(env: str, files: list[tuple] | None, long_: list[str] | None) -> list[str]:
    """Where the pilot's env.txt does not record what the driver does before a Phase R load pilot."""
    why = []
    if not re.search(r"^pilot: load-r1 ", env, re.M):
        why.append("env.txt does not record a Phase R load pilot (pilot: load-r1)")
    if not re.search(r"^git: [0-9a-f]{40} \d+ modified tracked files$", env, re.M):
        why.append("env.txt records no commit")
    if files is not None:
        reg = {m: f"{path} sha256 {sha} ({size} bytes)" for m, path, sha, size in files}
        for head, name in (("old model file", "qwen4-old"), ("new model file", "qwen4"),
                           ("its second file", "qwen4-second")):
            if not re.search(rf"^{head}: {re.escape(reg[name])}$", env, re.M):
                why.append(f"env.txt has no `{head}:` line with the registered path, sha256 and size")
        if not re.search(r"^model check: checked: 4 files, 3 distinct", env, re.M):
            why.append("env.txt does not record the four splits, three distinct files, hashed")
    if re.search(r"^Qwen3\.6's file: ", env, re.M):
        why.append("env.txt records Qwen3.6's file, which Phase R does not run")
    if not re.search(r"^kernel log: read by sudo -n journalctl -k before the run$", env, re.M):
        why.append("env.txt does not record that the kernel log was read before the pilot")
    if long_ is not None and not re.search(rf"^Phase R pilot's further prompts: {re.escape(','.join(long_))}$", env,
                                           re.M):
        why.append("env.txt does not record bench/r_plan.py's further prompts")
    return why


def control(pilot: Path) -> dict:
    """The control's verdict and what it read, as r_control.json holds it. `final` are the reasons no further
    pilot may follow, `spends` those that use the one further pilot whatever their cause is said to be; both
    are among `reasons`."""
    why: list[str] = []
    final: list[str] = []
    spends: list[str] = []

    def ends(reason: str) -> None:
        why.append(reason)
        final.append(reason)

    def uses(reason: str) -> None:
        why.append(reason)
        spends.append(reason)

    env = D.read_text(pilot / "env.txt") or ""
    git = re.search(r"^git: ([0-9a-f]{40}) (\d+) modified tracked files$", env, re.M)
    files, fwhy = got_or_why("Phase R's two files", RPL.files)
    if fwhy:
        why.append(fwhy)
    long_, lwhy = got_or_why("the pilot's further prompts", lambda: list(pilot_prompts()))
    if lwhy:
        why.append(lwhy)
    why += env_problems(env, files, long_)
    if not (pilot / "RUN_COMPLETE").exists():
        why.append("the driver did not write RUN_COMPLETE")
    if (pilot / "STOPPED.txt").exists():
        why.append(f"the pilot was stopped: {(D.read_text(pilot / 'STOPPED.txt') or '').strip()}")
    sub = pilot / SUB
    for f, what, last in STOPS:
        if (sub / f).exists():
            (ends if last else why.append)(f"the pilot stopped: {what} ({f})")
    if not ((sub / "RUN_COMPLETE.json").exists() or (sub / "RUN_FAILED.json").exists()):
        why.append(f"the runner wrote neither {SUB}/RUN_COMPLETE.json nor {SUB}/RUN_FAILED.json")
    build, reg_record, bwhy = NR.read_build()
    want = NR.expected(build) if build is not None else None
    tree = build["tree"] if build is not None else None
    if build is None:
        why.append(bwhy)
    failed = sub / "RUN_FAILED.json"
    if failed.exists():
        got = read_json(failed)
        problems = got.get("problems") if isinstance(got, dict) else None
        listed = problems if isinstance(problems, list) and problems else ["it lists no problem that can be read"]
        why += [f"{SUB}/RUN_FAILED.json: {x}" for x in listed]
    first = H.prompt_meta()[0][:PP.PILOT_PROMPTS]
    man = read_json(sub / "manifest.json")
    p = manifest_problem(man, want, tree, reg_record, long_, first)
    if p:
        why.append(p)
    man = man if isinstance(man, dict) else {}
    if files is not None:
        why += file_problems(man, files)
    if want is not None and man.get("server_lib_sha256") != {BUILD: want[BUILD]["lib_sha256"]}:
        why.append(f"{SUB}/manifest.json: the libraries beside the binary are not the record's")
    floors, floor_why = registered_floors()
    if floor_why:
        why.append(floor_why)
    opening = NP.files()["qwen4"]["generation_opening"]
    records = {}
    for arm in ARMS:
        r = read_json(sub / f"{arm}__rep0.json")
        if isinstance(r, dict):
            records[arm] = r
    mapped0 = next((D.mapped_sig(s) for r in records.values() for s in r.get("servers") or []
                    if "error" not in D.mapped_sig(s)), None)
    if records:
        why += GC.zeroed_problems(pilot, man, list(records.values()))
    counts, collapses = {}, []
    for arm in ARMS:
        r = records.get(arm)
        if r is None:
            why.append(f"{arm}: no record")
            continue
        n, mtp = level(arm), D.is_mtp(base(arm))
        rows = r.get("rows") or []
        crashed = r.get("crashed") if isinstance(r.get("crashed"), list) else []
        servers = r.get("servers") or []
        for c in crashed:
            ends(f"{arm}: a crash in the pilot (class {c.get('class')}, {c.get('phase')}"
                 f"{'' if c.get('kernel_log_read', True) else ', the kernel log unreadable'}), which is not retried "
                 f"past")
        if r.get("hang"):
            ends(f"{arm}: a hang in the pilot (at {r['hang'].get('tag')}), which is not retried past")
        if len(servers) != 1:
            why.append(f"{arm}: {len(servers)} server instances, not one")
        if not rows:
            why.append(f"{arm}: answered no request, so its server's checks were never made")
        long_arm = mtp and n > 1
        want_tags = first + ((long_ or []) if long_arm else [])
        if r.get("queued") != want_tags:
            why.append(f"{arm}: its queue is {r.get('queued')}, not {want_tags}")
        if sorted(str(x.get("tag")) for x in rows) != sorted(want_tags):
            why.append(f"{arm}: answered {sorted(str(x.get('tag')) for x in rows)}, not {sorted(want_tags)}")
        memory = []
        for s in servers:
            k = s.get("instance")
            p = server_problem(s, arm, man, want, mapped0)
            if p:
                why.append(f"{arm} instance {k}: {p}")
            if s.get("slot_problems") != []:
                why.append(f"{arm} instance {k}: its slots' counts do not match its log: {s.get('slot_problems')}")
            if s.get("degrade_lines") != 0:
                why.append(f"{arm} instance {k}: `{GC.DEGRADE}` lines: {s.get('degrade_lines')}")
            w = s.get("warmup") if isinstance(s.get("warmup"), dict) else {}
            if (w.get("ok"), w.get("slots"), w.get("requests")) != (True, list(range(n)), n):
                why.append(f"{arm} instance {k}: its warm-up is not {n} requests, one to each slot ({w!r})")
            if not long_arm and w.get("in_flight") != n:
                why.append(f"{arm} instance {k}: at most {w.get('in_flight')} of its {n} warm-ups were in flight "
                           f"at once")
            np_ = s.get("n_pilot") if isinstance(s.get("n_pilot"), dict) else {}
            tail = np_.get("rendered_tail")
            end = opening if thinks(arm) else opening + PC.EMPTY_THINK
            if np_.get("rendered_think") is not thinks(arm) or not (isinstance(tail, str) and tail.endswith(end)):
                why.append(f"{arm} instance {k}: the prompt it renders for the first prompt ends with "
                           f"{(tail or '')[-len(end) - 8:]!r}, not {end!r} (thinking {'on' if thinks(arm) else 'off'})")
            if not (isinstance(np_.get("rss_mib"), int) and isinstance(np_.get("host_available_mib"), int)):
                why.append(f"{arm} instance {k}: its resident memory and the host's available memory are not recorded")
            if not isinstance(s.get("n_ready_s"), (int, float)):
                why.append(f"{arm} instance {k}: its time from start to ready is not recorded")
            memory.append({"instance": k, "rss_mib": np_.get("rss_mib"),
                           "host_available_mib": np_.get("host_available_mib"), "ready_s": s.get("n_ready_s")})
        if long_arm and r.get("max_client_requests_in_flight") != n:
            why.append(f"{arm}: its pilot requests after the warm-up reached at most "
                       f"{r.get('max_client_requests_in_flight')} in flight, not {n}")
        totals = []
        for s in servers:
            text = D.read_text(sub / str(s.get("server_log") or "")) if s.get("server_log") else None
            if text is None:
                why.append(f"{arm} instance {s.get('instance')}: its server log cannot be read")
                continue
            for x in HC.log_problems(arm, s.get("instance"), text):
                (uses if "a failed memory margin" in x else why.append)(x)
            totals += [int(x) for x in GC.CUDA_TOTAL.findall(text)]
        peak = (r.get("load_pilot") or {}).get("peak_mib")
        if not totals or len(set(totals)) != 1:
            why.append(f"{arm}: its server logs give CUDA's total as {sorted(set(totals))}, not one value")
        else:
            if totals[0] != CUDA_TOTAL_MIB:
                why.append(f"{arm}: its server logs give CUDA's total as {totals[0]} MiB, not the registered "
                           f"{CUDA_TOTAL_MIB}")
            if not isinstance(peak, int):
                why.append(f"{arm}: its peak memory is not recorded")
            elif peak > totals[0] - MARGIN_MIB:
                uses(f"{arm}: peak {peak} MiB, not at least {MARGIN_MIB} MiB under the {totals[0]} MiB CUDA reports")
        if not mtp and any(x.get("draft_n") or x.get("drafted_any") for x in rows):
            why.append(f"{arm}: a baseline whose request drafted tokens")
        for x in rows:
            t = x.get("tag")
            kept = sorted(k for k in x if k not in PC.ROW_KEYS)
            if kept:
                why.append(f"{arm} {t}: the row keeps {kept}")
            if not isinstance(x.get("prompt_ms"), (int, float)):
                why.append(f"{arm} {t}: its row does not keep the request's prompt_ms")
            if x.get("within_limit") is False:
                ends(f"{arm} {t}: a request unanswered within {PP.HANG_S} s while its server lived, a hang, which "
                     f"is not retried past")
            elif x.get("within_limit") is not True:
                why.append(f"{arm} {t}: its row does not say whether it came within {PP.HANG_S} s")
            if (x.get("think"), x.get("concurrency")) != (thinks(arm), n):
                why.append(f"{arm} {t}: sent with thinking {x.get('think')} at {x.get('concurrency')} in flight")
            if x.get("slot") not in range(n):
                why.append(f"{arm} {t}: sent to slot {x.get('slot')!r}, not one of its {n}")
            why += IC.stream_problems(base(arm), x)
            if thinks(arm) and not x.get("n_reasoning_chars"):
                why.append(f"{arm} {t}: its response carries no reasoning text")
            if not thinks(arm) and x.get("n_reasoning_chars") != 0:
                why.append(f"{arm} {t}: thinking off, its response carries reasoning text "
                           f"({x.get('n_reasoning_chars')} characters)")
            why += PC.step_problems(arm, x)
            if x.get("collapse"):
                collapses.append({"arm": arm, "tag": t, "rule": x["collapse"], "unit": x.get("collapse_unit")})
        two = [x for x in rows if x.get("tag") in first]
        drafted = sum(x.get("draft_n") or 0 for x in two)
        accepted = sum(x.get("draft_n_accepted") or 0 for x in two)
        if mtp and floors is not None:
            floor = floors[KEY[arm]]
            if sorted(str(x.get("tag")) for x in two) != sorted(first):
                why.append(f"{arm}: acceptance not measured on its first two prompts")
            elif not drafted:
                why.append(f"{arm}: it drafted nothing over its first two prompts")
            elif accepted / drafted < floor:
                uses(f"{arm}: over its first two prompts it accepted {accepted} of {drafted} drafted tokens, less "
                     f"than the registered floor {floor:.3f}")
        counts[arm] = {"answered": len(rows), "level": n, "think": thinks(arm), "drafted": drafted,
                       "accepted": accepted, "peak_mib": peak, "instances": len(servers), "memory": memory,
                       "max_in_flight": r.get("max_client_requests_in_flight"),
                       "crashes": [{"tag": c.get("tag"), "class": c.get("class"), "phase": c.get("phase"),
                                    "kernel_log_read": c.get("kernel_log_read")} for c in crashed]}
    return {"verdict": "fail" if why else "pass", "reasons": why, "final": final, "spends": spends,
            "pilot": pilot.name, "commit": git.group(1) if git else None,
            "modified": int(git.group(2)) if git else None, "counts": counts, "collapses": collapses,
            "floors": floors, "further_prompts": long_}


def note_kind(pilot: Path) -> tuple[str | None, str | None]:
    """(the kind a failed pilot's dated note gives, "fault" or "other", why there is none). The note is
    CAUSE.txt in the pilot's directory, one line each of `date: YYYY-MM-DD`, `kind: fault` (of the harness,
    the build or the files) or `kind: other`, and `cause: <what happened>`."""
    text = D.read_text(pilot / NOTE)
    if text is None:
        return None, f"{pilot.name}/{NOTE} is missing"
    got = [re.findall(p, text, re.M) for p in (r"^date: (\d{4}-\d\d-\d\d)$", r"^kind: (fault|other)$",
                                               r"^cause: (\S.*)$")]
    if [len(x) for x in got] != [1, 1, 1]:
        return None, f"{pilot.name}/{NOTE} does not give one date, one kind (fault or other) and one cause"
    return got[1][0], None


def history(root: Path) -> list[str]:
    """Why the load pilots under `root` leave room for no further pilot and no run: none when they do. Each
    rload_<stamp> there is read again from its records. A failed one with a final reason ends the phase; every
    other failed one needs its dated note; and of those that are not a fault of the harness, the build or the
    files (an acceptance floor or the memory margin, or a note of kind other) there may be one."""
    if not root.is_dir():
        return [f"{root} is not a directory"]
    why, used = [], []
    for d in sorted(x for x in root.iterdir() if x.is_dir() and PILOT_DIR.fullmatch(x.name)):
        v = control(d)
        if v["verdict"] == "pass":
            continue
        if v["final"]:
            why.append(f"{d.name}: {v['final'][0]}: this phase does not run as registered")
            continue
        kind, no = note_kind(d)
        if no:
            why.append(f"{d.name} failed and has no dated note of its cause: {no}")
        if v["spends"] or kind == "other":
            used.append(d.name)
    if len(used) > 1:
        why.append(f"{len(used)} load pilots failed other than on a fault of the harness, the build or the files "
                   f"({', '.join(used)}): the one further pilot is used, and this phase does not run as registered")
    return why


def report_problems(env: str) -> list[str]:
    """What analysis/r_report.py reads of the control from a run's env.txt: the reasons the run has no load
    pilot that passed at its commit, or at an ancestor that differs from it in PREREGISTRATION.md alone."""
    pc = POSITIVE.search(env)
    if not pc:
        return ["env.txt records no passing control from a Phase R load pilot"]
    git = re.search(r"^git: ([0-9a-f]{40}) (\d+) modified tracked files$", env, re.M)
    if not (git and git.group(1) == pc.group(2)):
        return [f"env.txt's control was required at commit {pc.group(2)}, the run's "
                f"{git.group(1) if git else 'is not recorded'}"]
    if git.group(2) != "0":
        return [f"env.txt records the run with {git.group(2)} modified tracked files"]
    return [f"env.txt's control: {x}" for x in G.pilot_commit_problems(pc.group(1), pc.group(2))]


def require(pilot: Path, sha: str) -> tuple[list[str], str | None]:
    """(why the pilot does not let a run at commit `sha` go, none when it does; the pilot's commit)."""
    why = []
    if not PILOT_DIR.fullmatch(pilot.resolve().name):
        why.append(f"{pilot.name} is not a Phase R load pilot's directory (rload_<stamp>)")
    now, saved = control(pilot), read_json(pilot / VERDICT)
    if saved is None:
        why.append(f"{pilot.name} has no {VERDICT}: run bench/r_control.py on it")
    elif saved != json.loads(json.dumps(now)):
        why.append(f"{VERDICT} is not what the records give now")
    if now["verdict"] != "pass":
        why.append("the control fails: " + "; ".join(now["reasons"]))
    why += G.pilot_commit_problems(now["commit"], sha)
    if now["modified"] != 0:
        why.append(f"the pilot ran with {now['modified']} modified tracked files")
    why += history(pilot.resolve().parent)
    return why, now["commit"]


def main(argv: list[str]) -> int:
    if argv[:1] == ["--require"]:
        if len(argv) != 4 or argv[2] != "--commit":
            print("usage: r_control.py --require PILOT_DIR --commit SHA")
            return 2
        pilot, sha = Path(argv[1]), argv[3]
        why, commit = require(pilot, sha)
        if why:
            print("refused: " + "; ".join(why))
            return 1
        print(f"pass {pilot.resolve()} pilot commit {commit} run commit {sha}")
        return 0
    if argv[:1] == ["--may-pilot"]:
        if len(argv) != 2:
            print("usage: r_control.py --may-pilot results/pilot")
            return 2
        why = history(Path(argv[1]))
        if why:
            print("refused: " + "; ".join(why))
            return 1
        print(f"pass: the load pilots under {argv[1]} leave room for another")
        return 0
    if len(argv) != 1:
        print("usage: r_control.py PILOT_DIR | --require PILOT_DIR --commit SHA | --may-pilot PILOTS_DIR")
        return 2
    pilot = Path(argv[0])
    v = control(pilot)
    (pilot / VERDICT).write_text(json.dumps(v, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Phase R load pilot, {pilot.name}: {v['verdict']}")
    for arm, c in v["counts"].items():
        mem = "; ".join(f"resident {m['rss_mib']} MiB, host available {m['host_available_mib']} MiB, ready after "
                        f"{m['ready_s']} s" for m in c["memory"])
        print(f"- {arm}: {c['answered']} requests answered at {c['level']} in flight, at most {c['max_in_flight']} "
              f"sent at once; accepted {c['accepted']} of {c['drafted']} drafted tokens over the first two prompts; "
              f"peak {c['peak_mib']} MiB; {mem or 'no memory record'}; crashes {c['crashes'] or 'none'}")
    for x in v["collapses"]:
        print(f"- collapse, listed: {x['arm']} {x['tag']} {x['rule']}")
    for r in v["reasons"]:
        print(f"- fails: {r}")
    if v["final"]:
        print("next: no further pilot; this phase does not run as registered")
    elif v["verdict"] == "fail":
        print(f"next: a dated note in {pilot / NOTE} (date:, kind: fault or other, cause:) before another pilot"
              + ("; this failure uses the one further pilot" if v["spends"] else ""))
    return 0 if v["verdict"] == "pass" else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
