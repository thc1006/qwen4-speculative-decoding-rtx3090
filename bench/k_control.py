"""Phase K's load pilot and its control, read from the pilot's records
(bench/K_HARNESS.md, item 9).

    python3 bench/k_control.py --mechanism results/pilot/kload_<stamp>
        what bench/run_d.sh runs in the pilot's EXIT trap, after the limit's
        restore and with the sampler stopped, before it removes the traces: the
        energy readings' mechanism checked from the sampler's record, the runner's
        records of each window and power.txt, and kept in k_mechanism.json as
        counts and outcomes, no time and no trace
    python3 bench/k_control.py results/pilot/kload_<stamp>
        reads the pilot, writes k_control.json beside it, exits 0 when it passes
    python3 bench/k_control.py --require results/pilot/kload_<stamp> --commit <sha>
        what bench/run_d.sh runs before D_RUN=k1: the control read again from the
        records, the same as k_control.json, passing, from a pilot that ran with
        no tracked file modified on <sha> (HEAD), or on an ancestor of it whose
        tree differs in PREREGISTRATION.md alone (analysis/g_report.py's
        `pilot_commit_problems`)

PREREGISTRATION.md, Phase K, "Load pilot". At each of the five limits, in
descending order and with no server alive, the driver set the limit, waited for
it and checked the clocks, then started each of the four arms once with the
run's argv, warmed it up and sent the first two of the 100 prompts, with the
sampler and the counter's marks as in the run; at the end it restored 420 W.
The checks are Phase M's control's (bench/m_control.py) for the four arms on
the new file at each limit: each server's commit, the libraries' sha256, the
model file named in each server's log and each MTP draft context, the MTP arms'
logged `n_max`, `n_min`, `p_min` and `backend_sampling`, a baseline that drafts
nothing, peak memory at least 512 MiB under the 24,123 MiB CUDA reports, and
stock clocks; and the mechanism's (`mechanism`): every change of the limit
agreed in all three readings; the enforced value read each block's limit before
and after each arm-run and in every record of the sampler; the counter read
exactly twice an arm-run, never between, rising; both marks confirmed and the
window's ends meeting the rule on CLOCK_MONOTONIC; field 186 read across each
arm-run with no gap above 0.25 s; and the card ending at 420 W with both
readings and `bench/gpu_state.sh --expect --limit 420` passing. A crash, which
leaves its arm-run without a window, is recorded and changes nothing else. The
pilot's ratio of the two readings is described and gates nothing.
"""
from __future__ import annotations

import importlib.util
import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import a_report as A  # noqa: E402
import d_report as D  # noqa: E402
import g_report as G  # noqa: E402
import h_report as H  # noqa: E402
import k2_predictions as K2  # noqa: E402
import k_report as KR  # noqa: E402
import m_report as M  # noqa: E402


def _bench(name: str):
    spec = importlib.util.spec_from_file_location(f"k_control_{name}", ROOT / "bench" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


GC = _bench("g_control")             # the pilot's keep rules and limits, Phase G's
HC = _bench("h_control")             # the scrubbed log's reading, Phase H's
MC = _bench("m_control")             # Phase M's row keys

ARMS = K2.ARMS
LIMITS = K2.LIMITS
REF = K2.REF
ATTEMPTS = GC.ATTEMPTS
TIMEOUT_S = GC.TIMEOUT_S
MARGIN_MIB = GC.MARGIN_MIB
CUDA_TOTAL_MIB = GC.CUDA_TOTAL_MIB
VERDICT = "k_control.json"
MECHANISM = "k_mechanism.json"
PILOT_PROMPTS = K2.PILOT_PROMPTS
ROW_KEYS = MC.ROW_KEYS
# a crash leaves its arm-run without a window and is no fault of the mechanism
CRASH_WHY = "the arm-run had a crash"
NUMBER = re.compile(r"\d+(?:\.\d+)?")


def sub(lim: int) -> str:
    return f"k1_{lim}"


def read_json(p: Path):
    return GC.read_json(p)


def untimed(text: str) -> str:
    """A reason as k_mechanism.json keeps it: its numbers gone, so that no time is kept."""
    return NUMBER.sub("#", text)


# ---- the mechanism, from the traces ---------------------------------------------------
def power_changes(text: str) -> list[dict]:
    """Each set in power.txt, its last try: {"label", "watts", "agreed"}."""
    last: dict = {}
    for line in text.splitlines():
        f = line.split("\t")
        if len(f) >= 8 and re.fullmatch(r"set \d+ W", f[2]):
            last[f[1]] = {"label": f[1], "watts": int(f[2].split()[1]), "agreed": f[7].startswith("read back")}
    return list(last.values())


def mechanism(pilot: Path) -> dict:
    """The energy readings' mechanism, as counts and outcomes."""
    why: list[str] = []
    text = D.read_text(pilot / "power.txt") or ""
    sets = power_changes(text)
    for x in sets:
        if not x["agreed"]:
            why.append(f"the change to {x['watts']} W ({x['label']}) never agreed in all three readings")
    wanted = [lim for lim in LIMITS[1:]]
    got = [x["watts"] for x in sets if x["label"].startswith("pilot_") and x["label"] != "pilot_end"]
    if got != wanted:
        why.append(f"the pilot set {got}, not each limit below {REF} W in descending order {wanted}")
    restore = [x for x in sets if x["label"] == "restore"]
    if not restore or not restore[-1]["agreed"] or restore[-1]["watts"] != REF:
        why.append(f"the EXIT trap's restore of {REF} W is not recorded as read back in all three readings")
    after = D.read_text(pilot / "gpu_state_after_restore.txt") or ""
    offsets = D.read_text(pilot / "offsets.txt") or ""
    if f"power_limit_w={REF}" not in after or f"enforced_power_limit_w={REF}" not in after \
            or f"bench/gpu_state.sh --expect --limit {REF} passed after the restore" not in offsets:
        why.append(f"bench/gpu_state.sh --expect --limit {REF} did not pass after the restore with both readings "
                   f"at {REF} W")
    for f in ("POWER_NOT_RESTORED", "OFFSETS_NOT_RESTORED", "SAMPLER_RESTORED"):
        if (pilot / f).exists():
            why.append(f"the pilot wrote {f}")
    smp = KR.sampler(pilot)
    if not smp["state"] or not smp["field"]:
        why.append("the sampler's record is empty")
    counts = {"changes": len(sets), "changes_agreed": sum(x["agreed"] for x in sets), "arm_runs": 0, "windows": 0,
              "crashed_arm_runs": 0, "counter_reads": sum(len(v) for v in smp["marks"].values()),
              "marks": len(smp["marks"]), "field_reads": len(smp["field"]), "state_rows": len(smp["state"])}
    ratios = {}
    for lim in LIMITS:
        d = pilot / sub(lim)
        for arm in ARMS:
            k = read_json(d / "k" / f"{arm}__rep0.json")
            if not isinstance(k, dict):
                why.append(f"{sub(lim)} {arm}: the runner kept no record of its window")
                continue
            counts["arm_runs"] += 1
            if k.get("limit") != lim:
                why.append(f"{sub(lim)} {arm}: its window's record names {k.get('limit')} W")
            w = KR.window(k, smp, lim)
            crashed = any(x.startswith(CRASH_WHY) for x in w["why"])
            counts["crashed_arm_runs"] += crashed
            for x in w["why"]:
                if not x.startswith(CRASH_WHY):
                    why.append(f"{sub(lim)} {arm}: {untimed(x)}")
            if w["energy"]:
                counts["windows"] += 1
            if w.get("log_counter_over_field") is not None:
                ratios[f"{lim} {arm}"] = round(100 * math.exp(w["log_counter_over_field"]), 2)
    if counts["counter_reads"] != 2 * counts["arm_runs"]:
        why.append(f"the counter was read {counts['counter_reads']} times over {counts['arm_runs']} arm-runs, not "
                   f"twice each")
    return {"verdict": "fail" if why else "pass", "reasons": why, "counts": counts,
            "counter_over_field_pct": ratios}


# ---- the control ----------------------------------------------------------------------
def manifest_problem(man, lim: int, want: dict | None, tree: str | None) -> str | None:
    """Why a limit's manifest is not the registered pilot, or None."""
    if not isinstance(man, dict):
        return f"{sub(lim)}/manifest.json is missing or not JSON"
    need = {"load_pilot": True, "pilot_set": None, "prompt_set": "h100", "kv": "q8_0", "ctx": str(D.CTX),
            "resume": True, "think": "on", "log_args": ["-lv", "4"], "common_args": list(A.COMMON),
            "arms": {a: D.flags_of(a) for a in ARMS}, "arm_env": {}, "repeats": 1, "order_mode": "cyclic",
            "max_tokens": K2.CAP, "cache_prompt": "off", "concurrency": 1,
            "prompt_file_sha256": KR.registered_prompt_sha(), "bin_suffix": f"-{H.ALT}",
            "arm_build": {a: H.ALT for a in ARMS},
            "build_record": {"path": H.HB.RECORD_REL, "sha256": KR.registered_record_sha()},
            "build_expect": want, "build_tree": tree, "model_suffix": D.MODEL_SUFFIX,
            "arm_target": {a: man.get("alt_target") for a in ARMS}}
    bad = sorted(k for k, v in need.items() if man.get(k) != v)
    if "stream" in man:
        bad.append("stream")
    k = man.get("k") if isinstance(man.get("k"), dict) else {}
    if k.get("limit") != lim or k.get("settle_from") is not None:
        bad.append("k")
    if bad:
        return f"{sub(lim)}/manifest.json is not the registered pilot: {bad}"
    return None


def zeroed_problems(pilot: Path, lim: int, man: dict, records: list[dict]) -> list[str]:
    """Phase G's check that the pilot ran at stock clocks (bench/g_control.py's `zeroed_problems`)
    with Phase K's gate at each limit and its restore's --expect --limit 420."""
    why = []
    rec = D.read_text(pilot / "offsets.txt")
    if rec is None:
        return ["the pilot has no offsets.txt"]
    core, mem = GC.boot_offsets()
    timed = [x for x in rec.splitlines() if GC.CLOCK.search(x)]
    if timed:
        why.append(f"offsets.txt carries a clock time ({timed[0]!r})")
    m = re.search(r"maximum clocks nvidia-smi reports with the offsets at 0: graphics (\d+) MHz, memory (\d+) MHz",
                  rec)
    zg = f"{m.group(1)},{m.group(2)}" if m else None
    for n in (f"checked before the change: sudo -n env DISPLAY=:0 nvidia-settings -t -q read '{core} {mem}'",
              "read back '0 0'", f"bench/gpu_state.sh --expect-zeroed {zg} --limit {REF} passed",
              f"restored: nvidia-settings -a {core}, {mem} exited 0 and read back '{core} {mem}'",
              f"bench/gpu_state.sh --expect --limit {REF} passed after the restore"):
        if n not in rec:
            why.append(f"offsets.txt does not show `{n}`")
    if zg is None:
        why.append("offsets.txt records no maximum clocks with the offsets at 0")
    if "RESTORE FAILED" in rec or (pilot / "OFFSETS_NOT_RESTORED").exists():
        why.append("the offsets were not restored (OFFSETS_NOT_RESTORED)")
    for f in ("gpu_state_zeroed.txt", "gpu_state_after.txt", f"gpu_state_pilot_{lim}.txt"):
        st = D.read_text(pilot / f) or ""
        if not ("graphics_clock_offset=0\n" in st and "memory_transfer_rate_offset=0\n" in st):
            why.append(f"{f} does not show both offsets at 0")
    st = D.read_text(pilot / f"gpu_state_pilot_{lim}.txt") or ""
    if f"power_limit_w={lim}" not in st or f"enforced_power_limit_w={lim}" not in st:
        why.append(f"gpu_state_pilot_{lim}.txt does not show {lim} W read both ways")
    gate = ["bash", "bench/gpu_state.sh", "--expect-zeroed", zg, "--limit", str(lim)]
    if man.get("crash_gate") != gate or man.get("offsets_zeroed") != zg:
        why.append(f"{sub(lim)}/manifest.json's crash gate is {man.get('crash_gate')!r}, not {gate!r}")
    for r in records:
        if r.get("crash_gate") != gate or r.get("offsets_zeroed") != zg:
            why.append(f"{sub(lim)} {r.get('arm')}: its record's crash gate is {r.get('crash_gate')!r}, not {gate!r}")
        if any(x.get("offsets_zeroed") != zg for x in r.get("rows") or []):
            why.append(f"{sub(lim)} {r.get('arm')}: a request recorded other zeroed clocks than {zg}")
        if any((c.get("crash_gate") or {}).get("argv") != gate for c in r.get("crashed") or []):
            why.append(f"{sub(lim)} {r.get('arm')}: a crash ran another gate than {' '.join(gate)}")
    return why


def limit_problems(pilot: Path, lim: int, want, tree, mapped0, tags: list[str]) -> tuple[list[str], dict, list]:
    """Phase M's control's checks of one limit's arm-runs: (reasons, counts by arm, excepted)."""
    why: list[str] = []
    d = pilot / sub(lim)
    for f, what in (("LOAD_STOPPED.json", "four attempts of a request crashed, a load failure among them"),
                    ("HANG.json", "a request went unanswered within the load pilot's 900 s while its server was "
                                  "alive"),
                    ("DRIVER_GONE.json", "the runner found its driver gone"),
                    ("CRASH_GATE_FAILED", "the zeroed check failed after a crash")):
        if (d / f).exists():
            why.append(f"{sub(lim)}: the pilot stopped: {what} ({f})")
    if not ((d / "RUN_COMPLETE.json").exists() or (d / "RUN_FAILED.json").exists()):
        why.append(f"the runner wrote neither {sub(lim)}/RUN_COMPLETE.json nor {sub(lim)}/RUN_FAILED.json")
    man = read_json(d / "manifest.json")
    p = manifest_problem(man, lim, want, tree)
    if p:
        why.append(p)
    man = man if isinstance(man, dict) else {}
    why += KR.model_problems(man, f"{sub(lim)}/manifest.json:")
    if want is not None and man.get("server_lib_sha256") != {b: want[b]["lib_sha256"] for b in H.BUILDS}:
        why.append(f"{sub(lim)}/manifest.json: the libraries beside the two binaries are not the record's")
    records = {a: r for a in ARMS for r in [read_json(d / f"{a}__rep0.json")] if isinstance(r, dict)}
    if records:
        why += zeroed_problems(pilot, lim, man, list(records.values()))
    counts, excepted = {}, []
    for arm in ARMS:
        r = records.get(arm)
        if r is None:
            why.append(f"{sub(lim)} {arm}: no record")
            continue
        rows = r.get("rows") or []
        crashed = r.get("crashed") if isinstance(r.get("crashed"), list) else []
        servers = {s.get("instance"): s for s in r.get("servers") or []}
        if not rows:
            why.append(f"{sub(lim)} {arm}: answered no request, so its server's checks were never made")
        f = M.arm_file(man, arm)
        for k, s in servers.items():
            ident = s.get("server_identity") or {}
            if any(x.get("server_instance") == k for x in rows):
                p = M.server_problem(s, arm, man, want, mapped0)
                if p:
                    why.append(f"{sub(lim)} {arm} instance {k}: {p}")
            elif ident.get("model_path") and not M.same_path(ident["model_path"], f):
                why.append(f"{sub(lim)} {arm} instance {k}: its server log names the model "
                           f"{ident['model_path']!r}, not its arm's file {f!r}")
            facts = s.get("server_log_facts") if isinstance(s.get("server_log_facts"), dict) else {}
            if D.is_mtp(arm) and facts.get("spec_params"):
                need = {**D.PARAMS[D.stem(arm)], "backend_sampling": 1}
                bad = {x: facts["spec_params"].get(x) for x, v in need.items()
                       if D._num(facts["spec_params"].get(x)) != v}
                if bad:
                    why.append(f"{sub(lim)} {arm} instance {k}: its log shows parameters {bad}, not {need}")
            elif not D.is_mtp(arm) and facts.get("spec_lines"):
                why.append(f"{sub(lim)} {arm} instance {k}: a baseline whose log shows speculation lines")
        totals = []
        for k, s in servers.items():
            text = D.read_text(d / str(s.get("server_log") or "")) if s.get("server_log") else None
            if text is None:
                why.append(f"{sub(lim)} {arm} instance {k}: its server log cannot be read")
                continue
            why += [f"{sub(lim)} {x}" for x in HC.log_problems(arm, k, text)]
            totals += [int(x) for x in GC.CUDA_TOTAL.findall(text)]
        if any(c.get("alloc_failure") for c in crashed):
            why.append(f"{sub(lim)} {arm}: a crash with an allocation failure, a failed memory margin")
        if D.is_baseline(arm) and any(x.get("draft_n") or x.get("drafted_any") for x in rows):
            why.append(f"{sub(lim)} {arm}: a baseline whose request drafted tokens")
        peak = (r.get("load_pilot") or {}).get("peak_mib")
        if not totals or len(set(totals)) != 1:
            why.append(f"{sub(lim)} {arm}: its server logs give CUDA's total as {sorted(set(totals))}, not one value")
        elif totals[0] != CUDA_TOTAL_MIB or not isinstance(peak, int) or peak > totals[0] - MARGIN_MIB:
            why.append(f"{sub(lim)} {arm}: peak {peak} MiB against CUDA's {totals[0]} MiB, not at least {MARGIN_MIB} "
                       f"MiB under the registered {CUDA_TOTAL_MIB}")
        by_tag = {x.get("tag"): x for x in rows}
        for t in tags:
            mine = [c for c in crashed if c.get("tag") == t]
            if t in by_tag:
                continue
            cls = [G.crash_class(c.get("xid_codes"), bool(c.get("n4_checkpoint"))) if c.get("kernel_log_read")
                   else "O" for c in mine]
            if len(mine) == ATTEMPTS and all(x in ("P", "O") for x in cls) and t in (r.get("unanswered") or []):
                excepted.append({"limit": lim, "arm": arm, "tag": t, "classes": cls})
                continue
            why.append(f"{sub(lim)} {arm} {t}: not answered within {ATTEMPTS} attempts and {TIMEOUT_S} s "
                       f"(crashes {cls or 'none'})")
        for x in rows:
            if x.get("tag") not in tags:
                why.append(f"{sub(lim)} {arm}: {x.get('tag')} is not a request of the pilot's list")
                continue
            if x.get("degrade_lines") != 0:
                why.append(f"{sub(lim)} {arm} {x.get('tag')}: `{GC.DEGRADE}` lines inside it: {x.get('degrade_lines')}")
            kept = sorted(k for k in x if k not in ROW_KEYS)
            if kept:
                why.append(f"{sub(lim)} {arm} {x.get('tag')}: the row keeps {kept}")
        counts[arm] = {"answered": len(rows), "crashes": [{"tag": c.get("tag"), "attempt": c.get("attempt"),
                                                            "class": c.get("class"), "error": c.get("error")}
                                                           for c in crashed],
                       "reached_512": sum(1 for x in rows if x.get("predicted_n") == K2.CAP),
                       "peak_mib": peak, "instances": len(servers)}
    return why, counts, excepted


def control(pilot: Path) -> dict:
    """The control's verdict and what it read, as k_control.json holds it."""
    why: list[str] = []
    env = D.read_text(pilot / "env.txt") or ""
    git = re.search(r"^git: ([0-9a-f]{40}) (\d+) modified tracked files$", env, re.M)
    if not re.search(r"^pilot: load-k1 ", env, re.M):
        why.append("env.txt does not record a Phase K load pilot (pilot: load-k1)")
    if not git:
        why.append("env.txt records no commit")
    reg = KR.registered_files()
    first = next((v for k, v in (reg or {}).items() if "00001-of" in k), None)
    if first is None or not re.search(rf"^new model file: {re.escape(first[0])} sha256 {first[1]} \({first[2]} bytes\)$",
                                      env, re.M) or not re.search(r"^model check: checked: 2 files, 2 distinct", env, re.M):
        why.append("env.txt does not record the new file and its second file hashed against their registered sha256")
    if not (pilot / "RUN_COMPLETE").exists():
        why.append("the driver did not write RUN_COMPLETE")
    if (pilot / "STOPPED.txt").exists():
        why.append(f"the pilot was stopped: {(D.read_text(pilot / 'STOPPED.txt') or '').strip()}")
    left = [p.name for p in (pilot / "sampler", pilot / "power.txt") if p.exists()]
    left += [f"{sub(lim)}/k" for lim in LIMITS if (pilot / sub(lim) / "k").exists()]
    if left:
        why.append(f"the pilot kept traces or timed records: {left}")
    mech = read_json(pilot / MECHANISM)
    if not isinstance(mech, dict) or mech.get("verdict") != "pass":
        why.append("the mechanism's checks did not pass: "
                   + ("; ".join(mech.get("reasons") or []) if isinstance(mech, dict) else f"no {MECHANISM}"))
    builds, bwhy = KR.read_builds()
    want = H.expected(builds) if builds is not None else None
    tree = builds[H.ALT].get("tree") if builds is not None else None
    if builds is None:
        why.append(bwhy)
    order, _ = H.prompt_meta()
    tags = order[:PILOT_PROMPTS]
    mapped0 = next((D.mapped_sig(s) for lim in LIMITS for a in ARMS
                    for r in [read_json(pilot / sub(lim) / f"{a}__rep0.json")] if isinstance(r, dict)
                    for s in r.get("servers") or [] if "error" not in D.mapped_sig(s)), None)
    counts, excepted = {}, []
    for lim in LIMITS:
        w, c, e = limit_problems(pilot, lim, want, tree, mapped0, tags)
        why += w
        counts[str(lim)] = c
        excepted += e
    return {"verdict": "fail" if why else "pass", "reasons": why, "pilot": pilot.name,
            "commit": git.group(1) if git else None, "modified": int(git.group(2)) if git else None,
            "counts": counts, "excepted": excepted,
            "mechanism": mech.get("counts") if isinstance(mech, dict) else None,
            "counter_over_field_pct": mech.get("counter_over_field_pct") if isinstance(mech, dict) else None}


def main(argv: list[str]) -> int:
    if argv[:1] == ["--mechanism"]:
        if len(argv) != 2:
            print("usage: k_control.py --mechanism PILOT_DIR")
            return 2
        pilot = Path(argv[1])
        v = mechanism(pilot)
        (pilot / MECHANISM).write_text(json.dumps(v, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"Phase K load pilot's mechanism, {pilot.name}: {v['verdict']}")
        for r in v["reasons"]:
            print(f"- fails: {r}")
        return 0 if v["verdict"] == "pass" else 1
    if argv[:1] == ["--require"]:
        if len(argv) != 4 or argv[2] != "--commit":
            print("usage: k_control.py --require PILOT_DIR --commit SHA")
            return 2
        pilot, sha = Path(argv[1]), argv[3]
        now, saved = control(pilot), read_json(pilot / VERDICT)
        why = []
        if saved is None:
            why.append(f"{pilot.name} has no {VERDICT}: run bench/k_control.py on it")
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
        print("usage: k_control.py PILOT_DIR | --mechanism PILOT_DIR | --require PILOT_DIR --commit SHA")
        return 2
    pilot = Path(argv[0])
    v = control(pilot)
    (pilot / VERDICT).write_text(json.dumps(v, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Phase K load pilot and its control, {pilot.name}: {v['verdict']}")
    for lim, by in v["counts"].items():
        for arm, c in by.items():
            print(f"- {lim} W {arm}: {c['answered']} requests answered on {c['instances']} servers, "
                  f"{c['reached_512']} reaching 512 tokens; peak {c['peak_mib']} MiB; crashes "
                  f"{[(x['tag'], x['attempt'], x['class'], x['error']) for x in c['crashes']] or 'none'}")
    print(f"- the mechanism: {v['mechanism']}")
    print(f"- counter over field 186, % (described, gates nothing): {v['counter_over_field_pct']}")
    for r in v["reasons"]:
        print(f"- fails: {r}")
    return 0 if v["verdict"] == "pass" else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
