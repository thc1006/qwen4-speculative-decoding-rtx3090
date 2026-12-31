#!/usr/bin/env python3
"""Phase T's load pilot control: Phase S's checks of a pilot server (bench/s_control.py), for the eight arms with
one request in flight, with the second host's CPUs, build record and CUDA total, the card's state at its start and
end, the interference rules over the pilot's samples (bench/t_watch.py), and a usable median of other processes'
cores. A crash or a hang is final; an acceptance floor or the memory margin uses the one further pilot (Phase S's
rules, `history`).

    python3 bench/t_control.py results/pilot/tload_<stamp>

Prints the verdict as JSON; exit 0 on a pass. Python 3 standard library only.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "bench"))
import n_builds as NB  # noqa: E402
import n_predictions as NP  # noqa: E402
import n_report as NR  # noqa: E402
import s_control as SC  # noqa: E402
import t_gate  # noqa: E402
import t_predictions as T  # noqa: E402
import t_watch  # noqa: E402

SUB = "t1"
CLIENT_CPUS = [16, 17, 18]
MARGIN_MIB = NP.MARGIN_MIB
PILOT_DIR = re.compile(r"tload_\d{8}_\d{6}")


def as_study_host(srv: dict) -> tuple[dict | None, str | None]:
    """A server of the second host as Phase S's checks read one. Its argv must pin it to this host's CPUs with
    `taskset -c` and it must have run on them; both are then written as the study host's, which S's checks hold."""
    argv = list(srv.get("argv") or [])
    if argv[:3] != ["taskset", "-c", T.SERVER_CPUS]:
        return None, f"its argv does not pin it to CPUs {T.SERVER_CPUS}: {argv[:3]}"
    if srv.get("cpus_allowed") != T.SERVER_CPUS:
        return None, f"it ran on CPUs {srv.get('cpus_allowed')!r}, not {T.SERVER_CPUS}"
    return dict(srv, argv=["taskset", "-c", T.S_SERVER_CPUS, *argv[3:]], cpus_allowed=T.S_SERVER_CPUS), None


def server_problem(srv: dict, arm: str, man: dict, want, mapped0) -> str | None:
    one, why = as_study_host(srv)
    return why if why else SC.server_problem(one, arm, man, want, mapped0)


def build() -> tuple[dict | None, str | None]:
    try:
        return NB.read_record(T.BUILD_RECORD_SHA, ROOT, rel=T.BUILD_RECORD), None
    except NB.RecordError as e:
        return None, f"the second host's build record: {e}"


def manifest_expected(want, tree, new: str | None, first: list[str]) -> dict:
    """The fields a Phase T load pilot's manifest holds, Phase S's pilot's with this host's."""
    return {"load_pilot": True, "pilot_set": None, "prompt_set": "h100", "think": "on", "log_args": ["-lv", "4"],
            "repeats": 1, "order_mode": "cyclic", "max_tokens": NP.CAP, "cache_prompt": "off", "logprobs": False,
            "concurrency": 1, "prompt_file": SC.PILOT_PROMPT_FILE, "prompt_file_sha256": NR.registered_prompt_sha(),
            "bin_suffix": NB.SUFFIX, "arm_build": {a: NB.BUILD for a in T.ARMS},
            "build_record": {"path": T.BUILD_RECORD, "sha256": T.BUILD_RECORD_SHA}, "build_expect": want,
            "build_tree": tree, "stream": True, "arm_streamed": {a: True for a in T.ARMS},
            "request_body": NR.REQUEST_BODY, "ignore_eos": False, "temperature": 0.0, "seed": 42,
            "prompt_tags": first, "client_cpus": CLIENT_CPUS, "model_suffix": NP.SUFFIX4, "p_run": True,
            "s_run": True, "t_run": True, "s_sub_blocks": json.loads(json.dumps(T.schedule())),
            "arm_think": {a: SC.thinks(a) for a in T.ARMS}, "arm_concurrency": {a: None for a in T.ARMS},
            "p_pilot_long": [], "kernel_log_cmd": T.KERNEL_LOG_CMD, "xid_wait_s": SC.XID_WAIT_S, "block": None,
            "arm_target": {a: new for a in T.ARMS}, "arms": {a: SC.D.flags_of(SC.base(a)) for a in T.ARMS},
            "only_tags": None, "request_limits": {"all": SC.PP.HANG_S}, "request_timeout_s": SC.PILOT_TIMEOUT_S,
            "pin_cpus": T.SERVER_CPUS, "threads": 8, "host": "<host>"}


def manifest_problem(man, need: dict) -> str | None:
    if not isinstance(man, dict):
        return f"{SUB}/manifest.json is missing or not JSON"
    bad = {k: man.get(k, "absent") for k, v in need.items() if man.get(k, "absent") != v}
    if bad:
        return f"{SUB}/manifest.json is not the registered pilot: {sorted(bad)}"
    other = [k for k in ("model2_suffix", "alt_target2", "n_build", "r_run") if man.get(k) is not None]
    return f"{SUB}/manifest.json names another phase's run ({other[0]})" if other else None


def env_problems(env: str, files) -> list[str]:
    why = []
    if not re.search(r"^pilot: load-t1 ", env, re.M):
        why.append("env.txt does not record a Phase T load pilot (pilot: load-t1)")
    if not re.search(r"^git: [0-9a-f]{40} 0 modified tracked files$", env, re.M):
        why.append("env.txt does not record a commit with no tracked file modified")
    if not re.search(rf"^build's record: {re.escape(T.BUILD_RECORD)} sha256 {T.BUILD_RECORD_SHA}; \d+ files, "
                     rf"0 differences$", env, re.M):
        why.append("env.txt does not record every file of the build with its record's sha256")
    for _, path, sha, _ in files or []:
        if not re.search(rf"^model file {re.escape(path)}: sha256 {sha}$", env, re.M):
            why.append(f"env.txt does not record {path} hashed to its registered sha256")
    if not re.search(rf"^kernel: {re.escape(T.KERNEL)}$", env, re.M):
        why.append("env.txt does not record the registered kernel")
    if not re.search(r"^kernel log: read by journalctl -k before the run$", env, re.M):
        why.append("env.txt does not record that the kernel log was read before the pilot")
    card = re.search(r"^card: (.*)$", env, re.M)
    if not card or not t_gate.recorded_ok(card.group(1)):
        why.append("env.txt does not record the card at offsets 0 and 350 W before the pilot")
    return why


def arm_checks(arm: str, r, sub: Path, first: list[str], man: dict, want, mapped0, floors, why: list[str],
               final: list[str], spends: list[str], collapses: list[dict], depth: int | None = None) -> dict | None:
    """One arm's record: Phase S's pilot checks for an arm with one request in flight. `depth`: the arm's, for an
    arm Phase S does not have (Phase W's depth 4)."""
    if r is None:
        why.append(f"{arm}: no record")
        return None
    depth = SC.DEPTH[arm] if depth is None else depth
    mtp = depth > 0
    rows, servers = r.get("rows") or [], r.get("servers") or []
    crashed = r.get("crashed") if isinstance(r.get("crashed"), list) else []
    for c in crashed:
        final.append(f"{arm}: a crash in the pilot (class {c.get('class')}, {c.get('phase')}), which is not retried "
                     "past")
        why.append(final[-1])
    if r.get("hang"):
        final.append(f"{arm}: a hang in the pilot (at {r['hang'].get('tag')}), which is not retried past")
        why.append(final[-1])
    if len(servers) != 1:
        why.append(f"{arm}: {len(servers)} server instances, not one")
    if r.get("queued") != first or sorted(str(x.get("tag")) for x in rows) != sorted(first):
        why.append(f"{arm}: its queue or answers are not its first two prompts")
    opening = NP.files()["qwen4"]["generation_opening"]
    totals = []
    for s in servers:
        k = s.get("instance")
        p = server_problem(s, arm, man, want, mapped0)
        if p:
            why.append(f"{arm} instance {k}: {p}")
        if s.get("slot_problems") != [] or s.get("degrade_lines") != 0:
            why.append(f"{arm} instance {k}: slot counts or `{SC.GC.DEGRADE}` lines")
        w = s.get("warmup") if isinstance(s.get("warmup"), dict) else {}
        if (w.get("ok"), w.get("slots"), w.get("requests"), w.get("in_flight")) != (True, [0], 1, 1):
            why.append(f"{arm} instance {k}: its warm-up is not one request ({w!r})")
        np_ = s.get("n_pilot") if isinstance(s.get("n_pilot"), dict) else {}
        if not (isinstance(np_.get("rss_mib"), int) and isinstance(np_.get("host_available_mib"), int)):
            why.append(f"{arm} instance {k}: its resident memory and the host's available memory are not recorded")
        if not isinstance(s.get("n_ready_s"), (int, float)):
            why.append(f"{arm} instance {k}: its time from start to ready is not recorded")
        tail = np_.get("rendered_tail")
        end = opening if SC.thinks(arm) else opening + SC.PC.EMPTY_THINK
        if np_.get("rendered_think") is not SC.thinks(arm) or not (isinstance(tail, str) and tail.endswith(end)):
            why.append(f"{arm} instance {k}: the prompt it renders does not end with {end!r}")
        text = SC.D.read_text(sub / str(s.get("server_log") or "")) if s.get("server_log") else None
        if text is None:
            why.append(f"{arm} instance {k}: its server log cannot be read")
            continue
        for x in SC.HC.log_problems(arm, k, text):
            why.append(x)
            if "a failed memory margin" in x:
                spends.append(x)
        totals += [int(x) for x in SC.GC.CUDA_TOTAL.findall(text)]
    peak = (r.get("load_pilot") or {}).get("peak_mib")
    if set(totals) != {T.CUDA_TOTAL_MIB}:
        why.append(f"{arm}: its server logs give CUDA's total as {sorted(set(totals))}, not {T.CUDA_TOTAL_MIB} MiB")
    elif not isinstance(peak, int):
        why.append(f"{arm}: its peak memory is not recorded")
    elif peak > T.CUDA_TOTAL_MIB - MARGIN_MIB:
        why.append(f"{arm}: peak {peak} MiB, not at least {MARGIN_MIB} MiB under {T.CUDA_TOTAL_MIB} MiB")
        spends.append(why[-1])
    if not mtp and any(x.get("draft_n") or x.get("drafted_any") for x in rows):
        why.append(f"{arm}: a baseline whose request drafted tokens")
    for x in rows:
        t = x.get("tag")
        kept = sorted(k for k in x if k not in SC.PC.ROW_KEYS)
        if kept:
            why.append(f"{arm} {t}: the row keeps {kept}")
        if not isinstance(x.get("prompt_ms"), (int, float)):
            why.append(f"{arm} {t}: its row does not keep the request's prompt_ms")
        if x.get("within_limit") is False:
            final.append(f"{arm} {t}: a request unanswered within {SC.PP.HANG_S} s while its server lived, a hang, "
                         "which is not retried past")
            why.append(final[-1])
        elif x.get("within_limit") is not True:
            why.append(f"{arm} {t}: its row does not say whether it came within {SC.PP.HANG_S} s")
        if (x.get("think"), x.get("concurrency"), x.get("slot")) != (SC.thinks(arm), 1, 0):
            why.append(f"{arm} {t}: sent with thinking {x.get('think')}, {x.get('concurrency')} in flight, slot "
                       f"{x.get('slot')}")
        why += SC.IC.stream_problems(SC.base(arm), x)
        if SC.thinks(arm) and not x.get("n_reasoning_chars") \
                or not SC.thinks(arm) and x.get("n_reasoning_chars") != 0:
            why.append(f"{arm} {t}: reasoning text of {x.get('n_reasoning_chars')} characters")
        why += SC.PC.step_problems(arm, x)
        if x.get("collapse"):
            collapses.append({"arm": arm, "tag": t, "rule": x["collapse"], "unit": x.get("collapse_unit")})
    drafted = sum(x.get("draft_n") or 0 for x in rows)
    accepted = sum(x.get("draft_n_accepted") or 0 for x in rows)
    if mtp and floors is not None:
        floor = floors[depth]
        if not drafted:
            why.append(f"{arm}: it drafted nothing over its first two prompts")
        elif accepted / drafted < floor:
            why.append(f"{arm}: accepted {accepted} of {drafted} drafted tokens, below the floor {floor:.3f}")
            spends.append(why[-1])
    return {"answered": len(rows), "drafted": drafted, "accepted": accepted, "peak_mib": peak}


def control(pilot: Path) -> dict:
    """The verdict, its reasons, and among them those that end the phase (`final`) and those that use the one
    further pilot (`spends`), as bench/s_control.py's `control` gives them."""
    why: list[str] = []
    final: list[str] = []
    spends: list[str] = []
    env = SC.D.read_text(pilot / "env.txt") or ""
    git = re.search(r"^git: ([0-9a-f]{40}) (\d+) modified tracked files$", env, re.M)
    files, fwhy = SC.got_or_why("Phase S's file", SC.SPL.files)
    why += [fwhy] if fwhy else []
    why += env_problems(env, files)
    for marker, what in (("STOPPED.txt", "the pilot was stopped"), ("INTERFERENCE.json", "an interference")):
        if (pilot / marker).exists():
            why.append(f"{what}: {(SC.D.read_text(pilot / marker) or '').strip()[:300]}")
    if not t_gate.recorded_ok(SC.D.read_text(pilot / "gpu_state_after.txt") or ""):
        why.append("the card at offsets 0 and 350 W at the end of the pilot is not recorded")
    if not (pilot / "RUN_COMPLETE").exists():
        why.append("the driver did not write RUN_COMPLETE")
    sub = pilot / SUB
    for f, what, last in SC.STOPS:
        if (sub / f).exists():
            why.append(f"the pilot stopped: {what} ({f})")
            if last:
                final.append(why[-1])
    if not ((sub / "RUN_COMPLETE.json").exists() or (sub / "RUN_FAILED.json").exists()):
        why.append(f"the runner wrote neither {SUB}/RUN_COMPLETE.json nor {SUB}/RUN_FAILED.json")
    if (sub / "RUN_FAILED.json").exists():
        got = SC.read_json(sub / "RUN_FAILED.json")
        why += [f"{SUB}/RUN_FAILED.json: {x}" for x in (got or {}).get("problems") or ["no problem listed"]]
    b, bwhy = build()
    why += [bwhy] if bwhy else []
    want = NR.expected(b) if b else None
    man = SC.read_json(sub / "manifest.json")
    first = first_prompts()
    p = manifest_problem(man, manifest_expected(want, b["tree"] if b else None,
                                                man.get("alt_target") if isinstance(man, dict) else None, first))
    why += [p] if p else []
    man = man if isinstance(man, dict) else {}
    if files is not None:
        why += [x.replace("s1/", f"{SUB}/") for x in SC.file_problems(man, files)]
    if want is not None and man.get("server_lib_sha256") != {NB.BUILD: want[NB.BUILD]["lib_sha256"]}:
        why.append(f"{SUB}/manifest.json: the libraries beside the binary are not the record's")
    floors, floor_why = SC.registered_floors()
    why += [floor_why] if floor_why else []
    records = {a: r for a in T.ARMS if isinstance(r := SC.read_json(sub / f"{a}__rep0.json"), dict)}
    mapped0 = next((SC.D.mapped_sig(s) for r in records.values() for s in r.get("servers") or []
                    if "error" not in SC.D.mapped_sig(s)), None)
    counts, collapses = {}, []
    for arm in T.ARMS:
        got = arm_checks(arm, records.get(arm), sub, first, man, want, mapped0, floors, why, final, spends,
                         collapses)
        if got:
            counts[arm] = got
    median = None
    watch = pilot / "watch.jsonl"
    if not watch.is_file():
        why.append("no watch.jsonl")
    else:
        c = t_watch.check(watch, None)
        why += sorted(c.broken.values())
        if not c.loaded:
            why.append("watch.jsonl shows no sample under load")
        if not c.own_use:
            why.append(f"watch.jsonl shows no sample in which NVML's per-process reading gives a run server "
                       f"{T.LOAD_UTIL} % or more")
        if not c.cpu_windows:
            why.append(f"watch.jsonl holds no {T.CPU_WINDOW_S} s window, so there is no baseline of other processes")
        else:
            median = t_watch.cpu_median(watch)
            if median > T.PILOT_CPU_MAX:
                why.append(f"other processes' median over the pilot is {median:.2f} cores, more than {T.PILOT_CPU_MAX}")
    return {"verdict": "fail" if why else "pass", "reasons": why, "final": final, "spends": spends,
            "pilot": pilot.name,
            "commit": git.group(1) if git else None, "modified": int(git.group(2)) if git else None,
            "counts": counts, "collapses": collapses, "cpu_median_cores": median}


def history(root: Path) -> list[str]:
    """Why the load pilots under `root` leave room for no further pilot and no run (bench/s_control.py `history`,
    Phase S's rules, for this phase's pilots): a final reason ends the phase; every other failed pilot needs its
    dated note (CAUSE.txt), and of those that are not a fault of the harness, the build or the files there may be
    one."""
    why, used = [], []
    for d in sorted(x for x in root.iterdir() if x.is_dir() and PILOT_DIR.fullmatch(x.name)):
        v = control(d)
        if v["verdict"] == "pass":
            continue
        if v["final"]:
            why.append(f"{d.name}: {v['final'][0]}: this phase does not run as registered")
            continue
        kind, no = SC.note_kind(d)
        if no:
            why.append(f"{d.name} failed and has no dated note of its cause: {no}")
        if v["spends"] or kind == "other":
            used.append(d.name)
    if len(used) > 1:
        why.append(f"{len(used)} load pilots failed other than on a fault of the harness, the build or the files "
                   f"({', '.join(used)}): the one further pilot is used, and this phase does not run as registered")
    return why


def first_prompts() -> list[str]:
    """Phase H's first prompts, which the pilot sends."""
    return list(SC.H.prompt_meta()[0][:T.PILOT_PROMPTS])


def main(argv: list[str]) -> int:
    if len(argv) != 1 or not PILOT_DIR.fullmatch(Path(argv[0]).name):
        print(__doc__, file=sys.stderr)
        return 2
    verdict = control(Path(argv[0]))
    print(json.dumps(verdict, indent=1, ensure_ascii=False))
    return 0 if verdict["verdict"] == "pass" else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
