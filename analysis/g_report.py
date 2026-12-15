"""Phase G's reading, as PREREGISTRATION.md fixes it (Phase G, "Rules" to
"Predictions").

    python3 analysis/g_report.py results/g1_<stamp>
    python3 analysis/g_report.py --retries N results/g1_<stamp>
        the requests bench/run_d.sh sends again in retry round N (1 after the
        square, 2 after the first round): one line per arm-run, `ARM BLOCK
        TAG,TAG,...`, the arm-run's requests with no counted attempt so far, in
        their registered order. An arm-run whose round-N directory exists has
        run that round and is not listed again.

One square of three arms, `baseline`, `spec-mtpe-n1` and `spec-mtpe-n2`, over
six blocks (two 3 x 3 Williams squares); each arm-run sends 32 requests, eight
documents at four levels, and a crash ends the request it hit, not the arm-run
(bench/retest_runner.py under BENCH_RESUME=on). For arm a, document p, block b
and level L, d(a, p, b, L) is the log decode rate (predicted_n / predicted_ms)
less the baseline's for p, b and L, and e(a, p, b, L) = d(a, p, b, L) -
d(a, p, b, 1024). Each quantity is averaged over the blocks in which it is
defined, then over documents, with Phase A's document and block terms and
Welch-Satterthwaite degrees of freedom (`a_report.combined`): the document term
is the spread of the per-document means over blocks, the block term the spread
of the per-block means over the documents defined in that block.

Four families, Bonferroni within each: the question (e at 65,536 and the top
level, 98.75 %), the decision (d there, 98.75 %), the choice (depth 1 against
depth 2 there, one-sided 97.5 % upper bounds against 0.98) and the step (the
log step cost at the top level less at 1,024, one-sided 97.5 % lower bounds).
The placebo, from the baseline's blocks in pairs (0, 1), (2, 3), (4, 5), gates
every verdict; d at 1,024 is the positive control. The crash rule is the
one-sided exact binomial of an MTP arm's own (D and O) crashes against the
baseline's, weighted by the prompt tokens each arm sent over all its attempts.

The report never stops on a run it cannot judge: it prints "No verdicts: ..."
with the reasons, and exits 1.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import re
import statistics as st
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import a_report as A  # noqa: E402
import d_report as D  # noqa: E402
import g_predictions as GP  # noqa: E402


def _bench(name: str):
    spec = importlib.util.spec_from_file_location(f"g_report_{name}", ROOT / "bench" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ARGV = _bench("d_argv_check")       # g1_argv: the report's argv with Phase G's -c and f16

RUN = "g1"
SEED = 20261215
BASE = "baseline"
MTP = ("spec-mtpe-n1", "spec-mtpe-n2")
ARMS = (BASE, *MTP)
REPEATS = 6
# the top level follows -c, 1,024 tokens under it (Phase G, "Prompts")
TOPS = {"131072": 130048, "122880": 121856, "114688": 113664}
LOW = (1024, 16384, 65536)
SHORT, MID = 1024, 65536
DOCS = tuple(GP.DOC_ORDER)          # b1 c1 b2 c2 b3 c3 b4 c4
ROUNDS = ("sq1", "retry", "retry2")
# the built prompts (bench/g_prompts.py build), each compared with the manifest's sha256 when present;
# the memory fallback's beside them in prompts_<ctx>, with their own manifest (prompt_dir, manifest_path)
PROMPT_DIR = ROOT / "bench" / "g_build" / "prompts"
MIN_TOKENS = A.MIN_TOKENS           # a request counts with at least 32 tokens, ended by length or stop
MAX_TOKENS = 512
MIN_BLOCKS = 4                      # blocks a document kept in a comparison needs
MAX_DOCS_OUT = 2                    # documents a judged level may lose, of eight
PAIRS = ((0, 1), (2, 3), (4, 5))    # the baseline's six blocks in run order, three pairs
PLACEBO_MIN_PAIRS = 2               # of three, for a document to enter the placebo at a level
PLACEBO_MIN_DOCS = 6                # documents the placebo needs at a level, or no verdicts there
ALPHA = 0.05
LEVEL4 = 1 - ALPHA / 4              # 98.75 %: the question, the decision, the placebo, the positive control
ONE_SIDED = 1 - ALPHA / 2           # 97.5 % one-sided: the choice and the step
WORTH_IT = A.WORTH_IT               # log 1.01: the decision's bound
NEAR_BEST = A.NEAR_BEST             # log 0.98: the choice's bound
CRASH_P = 0.05
WINDOW_S = 60                       # the sensitivity window on since_ready_s
SPAN, SPAN_TIMES = 200, 3           # a repetition loop: a 200-character span three or more times
COLLAPSE = D.COLLAPSE
# the vCPUs llama-server is pinned to (bench/run_d.sh)
CPUS = ("0-7", "0,1,2,3,4,5,6,7")


def manifest_path(ctx: str) -> Path:
    """The prompts' manifest of a run at -c ctx: the registered one, or the memory
    fallback's own file beside it (bench/g_prompts.py's manifest_path)."""
    if ctx not in TOPS:
        raise SystemExit(f"-c {ctx!r} is not one of {', '.join(TOPS)}")
    return ROOT / "bench" / ("g_prompts_manifest.json" if ctx == "131072" else f"g_prompts_manifest_{ctx}.json")


def prompt_dir(ctx: str) -> Path:
    """Where the prompt files of a run at -c ctx are built (bench/g_prompts.py's prompts_dir)."""
    if ctx not in TOPS:
        raise SystemExit(f"-c {ctx!r} is not one of {', '.join(TOPS)}")
    return PROMPT_DIR if ctx == "131072" else PROMPT_DIR.with_name(f"{PROMPT_DIR.name}_{ctx}")


def read_manifest(ctx: str) -> dict:
    """The manifest of a run at -c ctx; its last level must be the run's top level."""
    try:
        man = json.loads(manifest_path(ctx).read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise SystemExit(f"bench/{manifest_path(ctx).name} cannot be read: {e}")
    if (man.get("lengths") or [None])[-1] != TOPS[ctx]:
        raise SystemExit(f"{manifest_path(ctx).name} gives levels {man.get('lengths')}, "
                         f"not a top level of {TOPS[ctx]} for -c {ctx}")
    return man


# ---- the registration ---------------------------------------------------------------
def registration() -> str:
    return " ".join((D.read_text(ROOT / "PREREGISTRATION.md") or "").split())


def registered_manifest_sha(ctx: str) -> str | None:
    """The prompts' manifest sha256 the registration gives for this -c, as
    bench/run_d.sh reads it: Phase G's "Material" for 131072, the fallback's
    addendum line naming `-c N` for the others."""
    if ctx == "131072":
        got = set(re.findall(r"`bench/g_prompts_manifest\.json`, sha256 `([0-9a-f]{64})`", registration()))
    else:
        text = D.read_text(ROOT / "PREREGISTRATION.md") or ""
        got = {s for line in text.splitlines() if f"`-c {ctx}`" in line for s in re.findall(r"`([0-9a-f]{64})`", line)}
    return got.pop() if len(got) == 1 else None


def phase_g_section() -> str:
    """Phase G's section of PREREGISTRATION.md as bench/run_d.sh cuts it (its awk
    line): from the `## Phase G:` heading to the next `## ` heading, its `### `
    addenda included; whitespace collapsed as in `registration()`."""
    out, on = [], False
    for line in (D.read_text(ROOT / "PREREGISTRATION.md") or "").split("\n"):
        if line.startswith("## Phase G:"):
            on = True
        elif on and line.startswith("## "):
            break
        if on:
            out.append(line)
    return " ".join(" ".join(out).split())


def registered_limits(top: int) -> dict[int, int] | None:
    """The per-level limits: the pilot's addendum's `BENCH_REQUEST_LIMITS=...`,
    else the "Hang" sentence, both from Phase G's section alone (as bench/run_d.sh
    reads them): a later phase's line is not Phase G's."""
    reg = phase_g_section()
    m = re.findall(r"`BENCH_REQUEST_LIMITS=([0-9:,]+)`", reg)
    if m:
        return {int(a): int(b) for a, b in (x.split(":") for x in m[-1].split(","))}
    m = re.search(r"a hang: (\d+) s at 1,024 and 16,384, (\d+) s at 65,536, (\d+) s at the top level", reg)
    if not m:
        return None
    a, b, c = (int(x) for x in m.groups())
    return {1024: a, 16384: a, 65536: b, top: c}


def registered_retention_range() -> tuple[float, float] | None:
    """Prediction 1's range: decode at the top level at X to Y of its rate at 1,024."""
    m = re.search(r"decode at the top level runs at ([0-9.]+) to ([0-9.]+) of its rate at 1,024", registration())
    return (float(m.group(1)), float(m.group(2))) if m else None


def prompt_meta(top: int, ctx: str = "131072") -> tuple[list[str], dict]:
    """The registered order of an arm-run's 32 tags and, per tag, its document,
    level, genre and the count with thinking on in the manifest of -c ctx."""
    man = read_manifest(ctx)
    src = json.loads((ROOT / "bench" / "g_sources.json").read_text(encoding="utf-8"))
    books = [d["id"] for d in src["documents"] if d["kind"] == "book"]
    code = [d["id"] for d in src["documents"] if d["kind"] == "code"]
    ids = {**{f"b{i + 1}": b for i, b in enumerate(books)}, **{f"c{i + 1}": c for i, c in enumerate(code)}}
    levels = [*LOW, top]
    rows = GP.williams(4)
    order, meta = [], {}
    for short, r in zip(DOCS, GP.LEVEL_ROWS):
        for li in rows[r]:
            lv = levels[li]
            p = next((x for x in man["prompts"] if x["doc"] == ids.get(short) and x["length"] == lv), None)
            tag = f"g_{short}_{lv}"
            meta[tag] = {"doc": short, "doc_id": ids.get(short), "level": lv,
                         "genre": "book" if short.startswith("b") else "code",
                         "tokens": int(p["n_tokens"]["on"]) if p else None}
            order.append(tag)
    return order, meta


def tag_of(doc: str, level: int) -> str:
    return f"g_{doc}_{level}"


def server_model(ctx: str = "131072") -> dict:
    return read_manifest(ctx)["server_model"]


# ---- one server, one request --------------------------------------------------------
def g_argv(man: dict, arm: str, ctx: str) -> list[str]:
    """The server's whole argv: the report's (d_report.argv_of) with `-c ctx -ctk
    f16 -ctv f16` (bench/d_argv_check.py's g1_argv)."""
    return ARGV.g1_argv(D.argv_of(man, arm), ctx)


def server_problem(srv: dict, arm: str, man: dict, ctx: str, lib0, mapped0, n_ubatch: int) -> str | None:
    """Why a server's answered requests do not count, or None (Phase D's "How every
    run works", Phase E's MTP checks for every server, and Phase G's "Rules")."""
    ident = srv.get("server_identity") or {}
    if (ident.get("commit") or "")[:9] != D.COMMIT:
        return f"its server log names commit {ident.get('commit')!r}"
    if Path(ident.get("model_path") or "").name != Path(man.get("target") or "?").name:
        return f"its server loaded {ident.get('model_path')!r}"
    if lib0 is not None and srv.get("server_lib_sha256") != lib0:
        return "its shared libraries differ from those hashed when the run started"
    if mapped0 is not None and D.mapped_sig(srv) != mapped0:
        return "its server mapped other shared objects than the run's first server"
    if srv.get("argv") != g_argv(man, arm, ctx):
        return "its argv differs from the registration"
    env = srv.get("server_env")
    got = ({k: v for k, v in env.items() if k.startswith(D.F_ENV_PREFIXES)}
           if isinstance(env, dict) and "error" not in env else env)
    if got != D.env_of(arm):
        return f"its server's environment shows {got!r}, not {D.env_of(arm)!r}"
    if srv.get("cpus_allowed") not in CPUS:
        return f"its server ran on vCPUs {srv.get('cpus_allowed')}"
    facts = srv.get("server_log_facts")
    if not isinstance(facts, dict):
        return "no facts read from its server log"
    if (facts.get("n_slots"), facts.get("n_ctx_slot")) != (1, int(ctx)):
        return f"its log shows n_slots {facts.get('n_slots')} and n_ctx_slot {facts.get('n_ctx_slot')}, not 1 and {ctx}"
    mtp = D.is_mtp(arm)
    if mtp:
        if not (facts.get("spec_started") and facts.get("spec_stats_types") == ["draft-mtp"]):
            return "its log does not show draft-mtp starting"
        p = facts.get("spec_params") or {}
        want = {**D.PARAMS[arm], "backend_sampling": 1}
        bad = {k: p.get(k) for k, v in want.items() if D._num(p.get(k)) != v}
        if bad:
            return f"its log shows parameters {bad}, not the registered {want}"
    elif facts.get("spec_lines"):
        return "a baseline whose log shows speculation lines"
    cf = srv.get("ctx_facts") or {}
    n_ctx = 2 if mtp else 1        # the target's context, and the draft context in an MTP arm
    ub, seq = cf.get("n_ubatch") or [], cf.get("n_ctx_seq") or []
    if len(ub) != n_ctx or any(x != n_ubatch for x in ub):
        return f"its log shows n_ubatch {ub}, not {n_ubatch} for each of its {n_ctx} contexts"
    if len(seq) != n_ctx or any(x != int(ctx) for x in seq):
        return f"its log shows n_ctx_seq {seq}, not {ctx} for each of its {n_ctx} contexts"
    if (cf.get("kv_k_types") or [])[:2] != ["f16", "f16"]:
        return f"its log shows K types {cf.get('kv_k_types')}, not K (f16) for the target's K/V and indexer"
    return None


def row_problem(row: dict, meta: dict) -> str | None:
    """Why an answered request does not count, its server aside, or None."""
    m = meta.get(row.get("tag"))
    if m is None:
        return f"{row.get('tag')} is not a registered request"
    n = m["tokens"]
    pn = (row.get("timings") or {}).get("prompt_n")
    up = (row.get("usage") or {}).get("prompt_tokens")
    if pn != n or up != n:
        return f"prompt_n {pn} and usage.prompt_tokens {up}, not the manifest's {n}"
    if row.get("degrade_lines") is None:
        return "its part of the server log was not read"
    if row["degrade_lines"] > 0:
        return "a `Drafts may degrade` line inside it"
    if not ((row.get("predicted_n") or 0) > 0 and (row.get("predicted_ms") or 0) > 0):
        return "a request with no tokens or no decode time"
    return None


def crash_class(codes, n4: bool) -> str:
    """P: an Xid 109 and no other Xid, no n - 4 checkpoint line; D: the same with
    it; O: anything else, a kernel log that could not be read (None) included."""
    if codes is not None and set(codes) == {109}:
        return "D" if n4 else "P"
    return "O"


def crash_counts_as(c: dict, arm: str) -> str | None:
    """The class a crash counts as in the crash rule: its class from the kernel
    log, or, when that could not be read, O in an MTP arm and none (left out of
    the count) in the baseline."""
    if not c.get("kernel_log_read"):
        return "O" if arm != BASE else None
    return crash_class(c.get("xid_codes"), bool(c.get("n4_checkpoint")))


# ---- the run ------------------------------------------------------------------------
def record_path(run_dir: Path, rnd: str, arm: str, block: int) -> Path:
    if rnd == "sq1":
        return run_dir / "sq1" / f"{arm}__rep{block}.json"
    return run_dir / f"{rnd}_{arm}_rep{block}" / f"{arm}__rep0.json"


def manifest_problems(man: dict, where: str, ctx: str, sha: str | None, order: list[str], arms: list[str],
                      square: bool, block: int | None = None) -> list[str]:
    """Every field of a manifest that differs from the registered run."""
    want = {k: v for k, v in A.MANIFEST.items() if k not in ("prompt_set_sha256", "n_prompts")}
    want.update({"prompt_set": "longctx", "ctx": ctx, "common_args": ARGV.g1_argv(list(A.COMMON), ctx),
                 "hardcap_suffix": None, "arms": {a: D.flags_of(a) for a in arms},
                 "arm_concurrency": {a: 1 for a in arms}, "arm_ctx": {a: ctx for a in arms},
                 "load_pilot": False, "port": D.PORT, "kv": "f16", "resume": True, "graph_debug": False,
                 "prompt_manifest_sha256": sha, "pilot_set": None, "registered_tags": order})
    if square:
        want.update({"schedule_seed": SEED, "order_mode": "williams", "repeats": REPEATS, "only_tags": None,
                     "block": None, "n_prompts": len(order)})
    else:
        want.update({"order_mode": "cyclic", "repeats": 1, "block": block})
    out = [f"{where} manifest {k} is {man.get(k)!r}, the registration {v!r}" for k, v in want.items()
           if man.get(k) != v]
    if not square and not (man.get("only_tags") and all(t in order for t in man["only_tags"])):
        out.append(f"{where} manifest only_tags is {man.get('only_tags')!r}, not tags of the registered list")
    if Path(man.get("target") or "").name != A.TARGET_NAME:
        out.append(f"{where} target is {man.get('target')!r}")
    reg = D.registered_target()
    got = {Path(x.get("path") or "").name: x.get("sha256") for x in man.get("target_files") or []}
    if not reg or got != {k: v[1] for k, v in reg.items()}:
        out.append(f"{where} target files hash to {got}, the registration {({k: v[1] for k, v in reg.items()})}")
    gate = man.get("crash_gate")
    if not (isinstance(gate, list) and gate[:3] == ["bash", "bench/gpu_state.sh", "--expect-zeroed"]
            and len(gate) == 4 and gate[3] == man.get("offsets_zeroed")):
        out.append(f"{where} crash gate is {gate!r}, not the zeroed check against the clocks recorded at the zeroing")
    return out


def load(run_dir: Path) -> dict:
    """Every attempt of every request, each marked counted or not, with the run's
    problems; SystemExit when the square's manifest cannot be read."""
    problems, notes = [], []
    man = D.read_json(run_dir / "sq1" / "manifest.json")
    if not isinstance(man, dict):
        raise SystemExit(f"{run_dir}/sq1/manifest.json is missing or not JSON")
    ctx = str(man.get("ctx"))
    if ctx not in TOPS:
        raise SystemExit(f"the square's -c is {ctx!r}, not one of {', '.join(TOPS)}")
    top = TOPS[ctx]
    order, meta = prompt_meta(top, ctx)
    sha = registered_manifest_sha(ctx)
    if sha is None:
        problems.append(f"PREREGISTRATION.md gives no single sha256 for the prompts' manifest at -c {ctx}")
    tree = manifest_path(ctx).read_bytes()
    if hashlib.sha256(tree).hexdigest() != sha:
        problems.append(f"bench/{manifest_path(ctx).name} in this tree is not the registered manifest")
    pdir = prompt_dir(ctx)
    by_file = {p["file"]: p["file_sha256"] for p in json.loads(tree)["prompts"]}
    if not pdir.is_dir():
        notes.append(f"{pdir.relative_to(ROOT) if pdir.is_relative_to(ROOT) else pdir} is not in this tree: the "
                     f"prompt files were not compared with the manifest's sha256")
    for f in sorted(pdir.glob("*.json")) if pdir.is_dir() else []:
        if hashlib.sha256(f.read_bytes()).hexdigest() != by_file.get(f.name):
            problems.append(f"{f.name} does not have the manifest's sha256")
    limits = registered_limits(top)
    if {str(k): v for k, v in (limits or {}).items()} != (man.get("request_limits") or {}):
        problems.append(f"sq1 manifest request_limits is {man.get('request_limits')!r}, the registration {limits!r}")
    problems += manifest_problems(man, "sq1", ctx, sha, order, list(ARMS), square=True)
    if man.get("runner_sha256") != hashlib.sha256((ROOT / "bench" / "retest_runner.py").read_bytes()).hexdigest():
        notes.append("the runner that ran is not byte-identical to bench/retest_runner.py in this tree")
    lib0 = man.get("server_lib_sha256")
    if not lib0:
        problems.append("the manifest holds no library hashes to compare servers with")
    records = {}
    for rnd in ROUNDS:
        for b in range(REPEATS):
            for arm in ARMS:
                f = record_path(run_dir, rnd, arm, b)
                if rnd != "sq1" and not f.parent.exists():
                    continue
                res = D.read_json(f)
                if rnd != "sq1":
                    rman = D.read_json(f.parent / "manifest.json") or {}
                    problems += manifest_problems(rman, f.parent.name, ctx, sha, order, [arm], square=False, block=b)
                    if rman.get("server_lib_sha256") != lib0:
                        problems.append(f"{f.parent.name} hashed other libraries when it started")
                    if (rman.get("target_sha256"), rman.get("target_files")) != \
                            (man.get("target_sha256"), man.get("target_files")):
                        problems.append(f"{f.parent.name} hashed another target than sq1 did")
                    if rman.get("offsets_zeroed") != man.get("offsets_zeroed"):
                        problems.append(f"{f.parent.name} ran against other zeroed clocks than sq1")
                if isinstance(res, dict):
                    if not isinstance(res.get("crashed"), list):
                        problems.append(f"{f.parent.name}/{f.name}: its crashes are not a list, as BENCH_RESUME=on "
                                        f"writes them")
                        res["crashed"] = []
                    if rnd != "sq1" and res.get("block") != b:
                        problems.append(f"{f.parent.name}/{f.name} records block {res.get('block')!r}, not {b}")
                    res["_dir"] = str(f.parent)
                    records[(rnd, arm, b)] = res
                elif rnd == "sq1" or f.parent.exists():
                    notes.append(f"{f.parent.name}/{f.name} is missing or not JSON")
    # what the run's first server mapped, the reference for every server after it
    first = [(b, a) for b, row in enumerate(man.get("schedule") or []) for a in row]
    mapped0 = next((D.mapped_sig(s) for b, a in first for s in (records.get(("sq1", a, b)) or {}).get("servers") or []
                    if "error" not in D.mapped_sig(s)), None)
    if mapped0 is None:
        problems.append("no server records what it mapped, so the libraries in use are unchecked")
    n_ubatch = int(server_model(ctx)["n_ubatch"])
    attempts = []
    for (rnd, arm, b), res in records.items():
        servers = {s.get("instance"): s for s in res.get("servers") or []}
        why_srv = {k: server_problem(s, arm, man, ctx, lib0, mapped0, n_ubatch) for k, s in servers.items()}
        for r in res.get("rows") or []:
            m = meta.get(r.get("tag")) or {}
            k = r.get("server_instance")
            why = (f"no record of its server instance {k}" if k not in servers else why_srv[k]) or row_problem(r, meta)
            attempts.append({"round": rnd, "arm": arm, "block": b, "tag": r.get("tag"), "doc": m.get("doc"),
                             "level": m.get("level"), "attempt": r.get("attempt"), "instance": k,
                             "since_ready_s": r.get("since_ready_s"), "answered": True, "row": r, "crash": None,
                             "ok": why is None, "why": why or "", "tokens": m.get("tokens") or 0})
        for c in res["crashed"]:
            m = meta.get(c.get("tag")) or {}
            cls = crash_class(c.get("xid_codes"), bool(c.get("n4_checkpoint"))) if c.get("kernel_log_read") else "O"
            if c.get("class") != cls:
                notes.append(f"{rnd} {arm} rep{b} {c.get('tag')} attempt {c.get('attempt')}: the runner classed its "
                             f"crash {c.get('class')}, its kernel log and server log give {cls}")
            # a crashed attempt counts its whole prompt; one before its request was sent, none
            sent = (m.get("tokens") or 0) if c.get("sent") else 0
            attempts.append({"round": rnd, "arm": arm, "block": b, "tag": c.get("tag"), "doc": m.get("doc"),
                             "level": m.get("level"), "attempt": c.get("attempt"),
                             "instance": c.get("server_instance"), "since_ready_s": c.get("since_ready_s"),
                             "answered": False, "row": None, "crash": c, "ok": False, "why": "crashed",
                             "tokens": sent})
    return {"man": man, "ctx": ctx, "top": top, "levels": [*LOW, top], "order": order, "meta": meta,
            "problems": problems, "notes": notes, "attempts": attempts, "records": records,
            "xids": D.kernel_xids(run_dir)}


def table(attempts: list[dict], rounds=ROUNDS) -> dict:
    """(arm, block, tag) -> the counted answered attempt, the first in round order."""
    out = {}
    for rnd in rounds:
        for a in attempts:
            if a["round"] == rnd and a["ok"]:
                out.setdefault((a["arm"], a["block"], a["tag"]), a)
    return out


def left_out(tab: dict) -> set:
    """(document, level) cells in which a counted request generated fewer than 32
    tokens or ended other than by length or stop: out of every comparison."""
    return {(a["doc"], a["level"]) for a in tab.values()
            if a["row"]["predicted_n"] < MIN_TOKENS or a["row"].get("finish_reason") not in ("length", "stop")}


def common_reason(attempts: list[dict]):
    """(reason, count, of) when, of the square's requests whose first attempt was
    answered, half or more do not count on it for one reason other than a crash
    that an answered first attempt of the baseline also shows; else None."""
    first = [a for a in attempts if a["round"] == "sq1" and a["answered"] and a["attempt"] == 1]
    why: dict = {}
    for a in first:
        if not a["ok"]:
            k = re.sub(r"\d+|'[^']*'|\{[^}]*\}|\[[^\]]*\]", "#", a["why"])
            why.setdefault(k, []).append(a["arm"])
    for k, arms in sorted(why.items(), key=lambda kv: -len(kv[1])):
        if len(arms) * 2 >= len(first) and BASE in arms:
            return k, len(arms), len(first)
    return None


def retries(run_dir: Path, n: int) -> list[tuple[str, int, list[str]]]:
    """(arm, block, tags) for retry round n: each arm-run's requests with no counted
    attempt in the rounds before it, in registered order."""
    data = load(run_dir)
    common = common_reason(data["attempts"])
    if common:
        raise SystemExit(f"{common[1]} of the square's {common[2]} requests whose first attempt was answered, a "
                         f"baseline's among them, do not count on it for one reason, '{common[0]}': it is the run's, "
                         f"and retries would repeat it")
    tab = table(data["attempts"], ROUNDS[:n])
    out = []
    for b in range(REPEATS):
        for arm in ARMS:
            if (run_dir / f"{ROUNDS[n]}_{arm}_rep{b}").exists():
                continue
            tags = [t for t in data["order"] if (arm, b, t) not in tab]
            if tags:
                out.append((arm, b, tags))
    return out


# ---- the estimator ------------------------------------------------------------------
def lr(a: dict) -> float:
    return D.rate(a["row"])


def build(fn, levels: tuple, out: set, blocks=range(REPEATS)) -> tuple[dict, list[str]]:
    """{(document, block): value} over the documents none of whose cells at these
    levels is left out, and the documents left out."""
    vals, gone = {}, []
    for p in DOCS:
        if any((p, lv) in out for lv in levels):
            gone.append(p)
            continue
        for b in blocks:
            v = fn(p, b)
            if v is not None:
                vals[(p, b)] = v
    return vals, gone


def estimate(vals: dict, level: float, gone=(), min_blocks: int = MIN_BLOCKS,
             min_docs: int = len(DOCS) - MAX_DOCS_OUT, units: tuple = DOCS) -> dict:
    """The mean over documents of each document's mean over its blocks, with a
    document and a block term and Welch-Satterthwaite degrees of freedom
    (a_report.combined). A document with fewer than `min_blocks` blocks is short
    and left out; the estimate is judged when at least `min_docs` documents stay.
    `units` are the documents in their order (analysis/h_report.py passes its
    prompts)."""
    per: dict = {}
    for (p, b), v in vals.items():
        per.setdefault(p, {})[b] = v
    short = [p for p in units if p not in gone and len(per.get(p, {})) < min_blocks]
    kept = [p for p in units if p not in gone and p not in short]
    out = {"docs": kept, "gone": list(gone), "short": short, "judged": len(kept) >= min_docs,
           "m": None, "lo": None, "hi": None, "se": None, "df": None, "level": level}
    blocks = sorted({b for p in kept for b in per[p]})
    if len(kept) < 2 or len(blocks) < 2:
        out["judged"] = False
        return out
    pp = [st.mean(per[p].values()) for p in kept]
    pb = [st.mean([per[p][b] for p in kept if b in per[p]]) for b in blocks]
    m, se, df = A.combined(pp, pb)
    lo, hi = A.interval(m, se, df, level)
    out.update(m=m, se=se, df=df, lo=lo, hi=hi, blocks=len(blocks), pp=pp, pb=pb)
    return out


def one_sided(level: float) -> float:
    """The two-sided level whose bounds are one-sided at `level`."""
    return 1 - 2 * (1 - level)


class Data:
    """The counted requests of a reading: rows by (arm, block, tag), cells left out."""

    def __init__(self, tab: dict, out: set, top: int):
        self.tab, self.out, self.top = tab, out, top

    def get(self, arm, b, p, lv):
        return self.tab.get((arm, b, tag_of(p, lv)))

    def lr(self, arm, b, p, lv):
        a = self.get(arm, b, p, lv)
        return lr(a) if a else None

    def d(self, arm, ref, lv):
        """arm against ref at one level, per (document, block)."""
        def f(p, b):
            x, y = self.lr(arm, b, p, lv), self.lr(ref, b, p, lv)
            return x - y if x is not None and y is not None else None
        return build(f, (lv,), self.out)

    def e(self, arm, ref, lv):
        """arm against ref at lv less at 1,024, per (document, block)."""
        def f(p, b):
            v = [self.lr(a, b, p, x) for a in (arm, ref) for x in (lv, SHORT)]
            return (v[0] - v[1]) - (v[2] - v[3]) if None not in v else None
        return build(f, (lv, SHORT), self.out)

    def within(self, arm, lv):
        """One arm's log rate at lv less at 1,024 (the baseline's retention)."""
        def f(p, b):
            x, y = self.lr(arm, b, p, lv), self.lr(arm, b, p, SHORT)
            return x - y if x is not None and y is not None else None
        return build(f, (lv, SHORT), self.out)

    def step_cost(self, arm, b, p, lv):
        """log S_N: the request's step time over the baseline's plain-token time for
        the same document, block and level."""
        a, base = self.get(arm, b, p, lv), self.get(BASE, b, p, lv)
        if not a or not base:
            return None
        r, q = a["row"], base["row"]
        acc = r.get("log_accepted")
        if not isinstance(acc, int) or q["predicted_n"] < 2:
            return None
        steps = r["predicted_n"] - 1 - acc
        if steps <= 0:
            return None
        return math.log((r["predicted_ms"] / steps) / (q["predicted_ms"] / (q["predicted_n"] - 1)))

    def step(self, arm):
        def f(p, b):
            hi, lo = self.step_cost(arm, b, p, self.top), self.step_cost(arm, b, p, SHORT)
            return hi - lo if hi is not None and lo is not None else None
        return build(f, (self.top, SHORT), self.out)

    def placebo(self, lv, e=True):
        """The baseline's first block of each pair less its second, at lv (d) or at
        lv less at 1,024 (e), per (document, pair)."""
        def f(p, k):
            b1, b2 = PAIRS[k]
            v = [self.lr(BASE, b, p, x) for x in ((lv, SHORT) if e else (lv,)) for b in (b1, b2)]
            if None in v:
                return None
            return (v[0] - v[1]) - (v[2] - v[3]) if e else v[0] - v[1]
        return build(f, (lv, SHORT) if e else (lv,), self.out, blocks=range(len(PAIRS)))


def placebo(data: Data) -> dict:
    """The placebo e at 65,536 and the top level, 98.75 %: each must contain 1. A
    level with fewer than six documents of at least two pairs is not computed and
    gets no verdicts; a level whose interval excludes 1 stops every verdict."""
    out = {}
    for lv in (MID, data.top):
        vals, gone = data.placebo(lv)
        est = estimate(vals, LEVEL4, gone, min_blocks=PLACEBO_MIN_PAIRS, min_docs=PLACEBO_MIN_DOCS)
        computed = est["judged"]
        ok = computed and est["lo"] <= 0 <= est["hi"]
        out[lv] = {"est": est, "computed": computed, "passes": ok,
                   "fails": computed and not ok}
    return out


# ---- the families -------------------------------------------------------------------
def verdict(family: str, est: dict) -> str:
    if family == "question":
        return "shrinks" if est["hi"] < 0 else "grows" if est["lo"] > 0 else "not shown to change"
    if family == "decision":
        return "above 1.01" if est["lo"] > WORTH_IT else "not above 1.01"
    if family == "choice":
        return "depth 1 more than 2 % slower" if est["hi"] < NEAR_BEST else "not shown more than 2 % slower"
    if family == "step":
        return "rises" if est["lo"] > 0 else "not shown to rise"
    if family == "positive":
        return "faster" if est["lo"] > 0 else "not shown faster"
    raise ValueError(family)


def comparisons(data: Data) -> list[dict]:
    """Every registered comparison, estimated: the four families and the positive control."""
    top = data.top
    out = []
    for arm in MTP:
        for lv in (MID, top):
            vals, gone = data.e(arm, BASE, lv)
            out.append({"family": "question", "arm": arm, "arms": (arm,), "level": lv,
                        "est": estimate(vals, LEVEL4, gone)})
    for arm in MTP:
        for lv in (MID, top):
            vals, gone = data.d(arm, BASE, lv)
            out.append({"family": "decision", "arm": arm, "arms": (arm,), "level": lv,
                        "est": estimate(vals, LEVEL4, gone)})
    for lv in (MID, top):
        vals, gone = data.d(MTP[0], MTP[1], lv)
        out.append({"family": "choice", "arm": f"{MTP[0]} against {MTP[1]}", "arms": MTP, "level": lv,
                    "est": estimate(vals, one_sided(ONE_SIDED), gone)})
    for arm in MTP:
        vals, gone = data.step(arm)
        out.append({"family": "step", "arm": arm, "arms": (arm,), "level": top,
                    "est": estimate(vals, one_sided(ONE_SIDED), gone)})
    for arm in MTP:
        vals, gone = data.d(arm, BASE, SHORT)
        out.append({"family": "positive", "arm": arm, "arms": (arm,), "level": SHORT,
                    "est": estimate(vals, LEVEL4, gone)})
    return out


def judge(comps: list[dict], failing: set, plac: dict, gated: bool) -> None:
    """Each comparison's verdict, or why it has none: the run's gates (the placebo
    failing among them), an arm failing the crash rule, a level whose placebo was
    not computed, or a level short of documents."""
    for c in comps:
        why = None
        lv = c["level"]
        if gated:
            why = "no verdicts in this run"
        elif any(a in failing for a in c["arms"]):
            why = f"{', '.join(a for a in c['arms'] if a in failing)} failing the crash rule"
        elif lv in plac and not plac[lv]["computed"]:
            why = f"the placebo at {lv:,} is not computed"
        elif not c["est"]["judged"]:
            e = c["est"]
            why = (f"{len(e['docs'])} documents kept ({', '.join(e['gone']) or 'none'} left out, "
                   f"{', '.join(e['short']) or 'none'} short of blocks)")
        c["judged"] = why is None
        c["why"] = why
        c["verdict"] = verdict(c["family"], c["est"]) if why is None else None


# ---- crashes ------------------------------------------------------------------------
def crash_rule(attempts: list[dict]) -> dict:
    """Per MTP arm: its own (D and O) crashes against the baseline's over the run,
    the prompt tokens each sent over all its attempts, and the one-sided exact
    binomial p of its share of the crashes against its share of the tokens."""
    tokens = {a: 0 for a in ARMS}
    own = {a: [] for a in ARMS}
    for x in attempts:
        if x["arm"] not in tokens:
            continue
        tokens[x["arm"]] += x["tokens"]
        if x["crash"] is not None and crash_counts_as(x["crash"], x["arm"]) in ("D", "O"):
            own[x["arm"]].append(x)
    out = {}
    kb, tb = len(own[BASE]), tokens[BASE]
    for arm in MTP:
        k, t = len(own[arm]), tokens[arm]
        p = GP.own_cause_p(k, t, kb, tb) if (k + kb == 0 or t + tb > 0) else None
        readable = sum(1 for x in own[arm] if x["crash"].get("kernel_log_read"))
        p_read = GP.own_cause_p(readable, t, kb, tb) if (readable + kb == 0 or t + tb > 0) else None
        failing = p is not None and p < CRASH_P
        out[arm] = {"own": k, "base": kb, "tokens": t, "base_tokens": tb,
                    "share": t / (t + tb) if t + tb else None, "p": p, "failing": failing,
                    "unreadable": k - readable,
                    # the verdict rests only on crashes whose kernel log could not be read
                    "rests_on_unreadable": failing and not (p_read is not None and p_read < CRASH_P)}
    return out


def p_crashes(attempts: list[dict], levels: list[int]) -> dict:
    """Described: each MTP arm's P crashes against the baseline's, by level and
    pooled, with the crash rule's test and weighting."""
    out = {}
    for arm in MTP:
        for lv in [*levels, None]:
            def sel(a, x):
                return x["arm"] == a and (lv is None or x["level"] == lv)
            k = sum(1 for x in attempts if sel(arm, x) and x["crash"] is not None
                    and crash_counts_as(x["crash"], arm) == "P")
            kb = sum(1 for x in attempts if sel(BASE, x) and x["crash"] is not None
                     and crash_counts_as(x["crash"], BASE) == "P")
            t = sum(x["tokens"] for x in attempts if sel(arm, x))
            tb = sum(x["tokens"] for x in attempts if sel(BASE, x))
            p = GP.own_cause_p(k, t, kb, tb) if (k + kb == 0 or t + tb > 0) else None
            out[(arm, lv)] = {"k": k, "kb": kb, "t": t, "tb": tb, "p": p}
    return out


# ---- sensitivity --------------------------------------------------------------------
def repeats_span(s: str, n: int = SPAN, times: int = SPAN_TIMES) -> bool:
    """Whether some n-character span occurs `times` times or more (overlaps counted)."""
    seen: dict = {}
    for i in range(0, max(len(s) - n + 1, 0)):
        k = s[i:i + n]
        seen[k] = seen.get(k, 0) + 1
        if seen[k] >= times:
            return True
    return False


def in_window(a: dict) -> bool:
    """A request sent within 60 s of its server becoming ready, on any server but
    instance 1 of an arm-run in the square (a retry invocation's instance 1 included)."""
    if a["round"] == "sq1" and a["instance"] == 1:
        return False
    s = a.get("since_ready_s")
    return isinstance(s, (int, float)) and s < WINDOW_S


def sensitivity(tab: dict, out: set) -> dict:
    """The four analyses' tables and left-out cells.

    Each analysis starts from the main reading's left-out cells (`out`) and adds
    its own; the cells are not recomputed on the requests an analysis keeps,
    as the registration's sensitivity text says: "cells left out in the main
    reading stay out"."""
    rep = {(a["doc"], a["level"]) for a in tab.values() if repeats_span(A.text(a["row"]))}
    full = {(a["doc"], a["level"]) for a in tab.values() if a["row"]["predicted_n"] != MAX_TOKENS}
    return {
        "without repetition loops": (tab, out | rep),
        f"without requests sent within {WINDOW_S} s of a restart": (
            {k: a for k, a in tab.items() if not in_window(a)}, out),
        "without requests answered in a retry round": ({k: a for k, a in tab.items() if a["round"] == "sq1"}, out),
        f"cells where every request reached {MAX_TOKENS} tokens": (tab, out | full),
    }


def compare(main: list[dict], other: list[dict]) -> list[tuple[dict, str]]:
    """Per comparison of the main reading with a verdict: 'same', 'reverses (A -> B)'
    or 'not reached' (the analysis leaves it unjudged)."""
    out = []
    for m, o in zip(main, other):
        if not m["judged"]:
            continue
        if not o["judged"]:
            out.append((m, "not reached"))
        elif o["verdict"] == m["verdict"]:
            out.append((m, "same"))
        else:
            out.append((m, f"reverses ({m['verdict']} -> {o['verdict']})"))
    return out


# ---- the decision -------------------------------------------------------------------
def _all3(xs):
    if any(x is False for x in xs):
        return False
    if any(x is None for x in xs):
        return None
    return True


def decision(comps: list[dict], top: int) -> tuple[str | None, str]:
    """The registered rule for requests of 65,536 tokens or more, over three-valued
    conditions (None where a comparison is not judged): taken only when every
    way the unjudged ones could have gone gives the same setting."""
    by = {(c["family"], c["arm"], c["level"]): c for c in comps}

    def cond(family, arm, lv, test):
        c = by.get((family, arm, lv))
        return test(c["est"]) if c and c["judged"] else None
    # the families' own verdicts, so that the rule and the table read one bound
    above = lambda e: verdict("decision", e) == "above 1.01"                           # noqa: E731
    slower = lambda e: verdict("choice", e) == "depth 1 more than 2 % slower"           # noqa: E731
    d1 = _all3([cond("decision", MTP[0], lv, above) for lv in (MID, top)])
    d2 = _all3([cond("decision", MTP[1], lv, above) for lv in (MID, top)])
    ch = _all3([cond("choice", f"{MTP[0]} against {MTP[1]}", lv, slower) for lv in (MID, top)])
    ex = _all3([ch, d2])

    def rule(c1, e, c2):
        if c1:
            return "depth 2" if e else "depth 1"
        return "depth 2" if c2 else "no speculation"
    opts = lambda x: (True, False) if x is None else (x,)   # noqa: E731
    got = {rule(a, b, c) for a in opts(d1) for b in opts(ex) for c in opts(d2)}
    if len(got) == 1:
        return got.pop(), ""
    return None, "the comparisons it needs are not all judged"


# ---- predictions --------------------------------------------------------------------
def predictions_output(ctx: str) -> Path:
    """analysis/g_predictions.py's output for -c ctx: g_predictions_output.md, or
    g_predictions_output_<ctx>.md for the memory fallback's contexts."""
    return ROOT / "analysis" / ("g_predictions_output.md" if ctx == "131072" else f"g_predictions_output_{ctx}.md")


def model_values(ctx: str = "131072") -> dict:
    """The predictions' output for -c ctx: per model and depth, e at 65,536 and at
    the top level, S(top)/S(1,024), and depth 2's margin at the top level over at
    1,024; nothing when the output's table is not for this context's top level."""
    text = D.read_text(predictions_output(ctx)) or ""
    top = TOPS[ctx]
    if not re.search(rf"^\| model \| depth \| R at 1,024 \|.* \| e at {top:,} \|$", text, re.M):
        return {}
    out: dict = {}
    for name, dep, *vals in re.findall(r"^\| (M\d [a-z ]+) \| (\d) \| ([0-9.]+) \| ([0-9.]+) \| ([0-9.]+) \| "
                                       r"([0-9.]+) \| ([0-9.]+) \| ([0-9.]+) \| ([0-9.]+) \|$", text, re.M):
        out.setdefault(name, {})[("e", int(dep), MID)] = float(vals[5])
        out[name][("e", int(dep), top)] = float(vals[6])
    for name, dep, ratio in re.findall(r"^\| (M\d [a-z ]+) \| (\d) \| [0-9.]+ \| [0-9.]+ \| [0-9.]+ \| ([0-9.]+) \|$",
                                       text, re.M):
        out.setdefault(name, {})[("S", int(dep))] = float(ratio)
    for name, ratio in re.findall(r"^- (M\d [a-z ]+): 1,024: [0-9.]+, .*; ([0-9.]+)$", text, re.M):
        out.setdefault(name, {})[("margin",)] = float(ratio)
    return out


def nearest(models: dict, key, value: float) -> str:
    have = [(abs(v[key] - value), n) for n, v in models.items() if key in v]
    return min(have)[1] if have else "-"


def predictions(data: Data, comps: list[dict], failing: set, gated: bool) -> list[tuple[str, str]]:
    """Each registered prediction scored: (statement, outcome)."""
    by = {(c["family"], c["arm"], c["level"]): c for c in comps}
    top = data.top
    out = []
    rng = registered_retention_range()
    vals, gone = data.within(BASE, top)
    e1 = estimate(vals, LEVEL4, gone)
    if gated:
        out.append(("1. retention at the top level", "not scored: no verdicts in this run"))
    elif rng is None or e1["m"] is None or not e1["judged"]:
        out.append(("1. retention at the top level", "not scored: not estimated"))
    else:
        r = math.exp(e1["m"])
        out.append((f"1. retention at the top level in {rng[0]} to {rng[1]}",
                    f"{'hit' if rng[0] <= r <= rng[1] else 'miss'} ({r:.4f})"))

    def scored(name, cs, test):
        cs = [c for c in cs if c]
        if gated:
            return name, "not scored: no verdicts in this run"
        if len(cs) < 2 or any(a in failing for c in cs for a in c["arms"]):
            return name, "not scored: an arm failing the crash rule"
        if any(not c["judged"] for c in cs):
            return name, "not scored: " + "; ".join(c["why"] for c in cs if not c["judged"])
        return name, "hit" if all(test(c) for c in cs) else "miss"
    out.append(scored("2. depths 1 and 2 faster at 1,024 (98.75 % lower bound above 1)",
                      [by.get(("positive", a, SHORT)) for a in MTP], lambda c: c["est"]["lo"] > 0))
    name, res = scored("3. the gain shrinks: e at the top level shown below 1 for depths 1 and 2",
                       [by.get(("question", a, top)) for a in MTP], lambda c: c["est"]["hi"] < 0)
    if res in ("hit", "miss"):
        mids = [by.get(("question", a, MID)) for a in MTP]
        if all(c and c["est"]["m"] is not None for c in mids):
            pts = all(c["est"]["m"] < 0 for c in mids)
            res = f"{res}; at 65,536 the point estimates are {'below' if pts else 'not both below'} 1"
    out.append((name, res))
    out.append(scored("4. the step cost rises: S at the top level over at 1,024 shown above 1",
                      [by.get(("step", a, top)) for a in MTP], lambda c: c["est"]["lo"] > 0))

    def margin(p, b):
        v = [data.lr(a, b, p, lv) for a in MTP for lv in (top, SHORT)]
        return (v[2] - v[0]) - (v[3] - v[1]) if None not in v else None
    vals, gone = build(margin, (top, SHORT), data.out)
    e5 = estimate(vals, LEVEL4, gone)
    if gated:
        out.append(("5. depth 2's margin over depth 1 smaller at the top level", "not scored: no verdicts in this run"))
    elif any(a in failing for a in MTP):
        out.append(("5. depth 2's margin over depth 1 smaller at the top level",
                    "not scored: an arm failing the crash rule"))
    elif e5["m"] is None or not e5["judged"]:
        out.append(("5. depth 2's margin over depth 1 smaller at the top level", "not scored: not estimated"))
    else:
        r = math.exp(e5["m"])
        out.append(("5. depth 2's margin over depth 1 smaller at the top level (point estimate below 1)",
                    f"{'hit' if r < 1 else 'miss'} ({r:.4f})"))
    return out


# ---- the report ---------------------------------------------------------------------
# what may change between the load pilot's commit and the run's: the pilot's
# addendum (its limits and cost), committed to the registration after the pilot
PILOT_TO_RUN = ("PREREGISTRATION.md",)
# the repository whose history the two commits are read from
GIT_ROOT = ROOT


ANCESTRY_REL = "docs/pilot_ancestry.json"


def recorded_ancestry() -> dict:
    """{"<pilot> <head>": [problems]}, as pilot_commit_problems gave them from a full clone."""
    try:
        return json.loads((ROOT / ANCESTRY_REL).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def pilot_commit_problems(pilot: str | None, head: str | None, repo: Path | None = None) -> list[str]:
    """Why a load pilot of commit `pilot` does not let a run at `head` go: none
    when they are the same, or when `pilot` is an ancestor of `head` and the two
    trees differ in PREREGISTRATION.md alone (bench/run_d.sh, bench/g_control.py
    --require and the report's gate apply this one rule)."""
    if not pilot or not head:
        return [f"the pilot's commit ({pilot}) or the run's ({head}) is not recorded"]
    if pilot == head:
        return []
    git = ["git", "-C", str(repo or GIT_ROOT)]
    anc = subprocess.run([*git, "merge-base", "--is-ancestor", pilot, head], capture_output=True, text=True)
    if anc.returncode not in (0, 1):
        # git cannot answer: a shallow clone, an archive, or a commit this clone does not hold. The committed
        # runs' answers were read from a full clone into ANCESTRY (analysis/disclosures.py --record)
        got = recorded_ancestry().get(f"{pilot} {head}")
        if got is not None:
            return list(got)
        full = subprocess.run([*git, "rev-parse", "--is-shallow-repository"], capture_output=True, text=True)
        if full.returncode == 0 and full.stdout.strip() == "false":
            return [f"git does not know the pilot's commit {pilot} or the run's {head} "
                    f"({anc.stderr.strip() or anc.returncode}), and {ANCESTRY_REL} has no answer for the pair"]
        return [f"git cannot tell whether the pilot's commit {pilot} is an ancestor of the run's {head} "
                f"({anc.stderr.strip() or anc.returncode}), and {ANCESTRY_REL} has no answer for the pair: this "
                "check needs a full clone of the repository"]
    if anc.returncode != 0:
        return [f"the pilot ran on commit {pilot}, which is not an ancestor of the run's {head}"
                + (f" ({anc.stderr.strip()})" if anc.stderr.strip() else "")]
    diff = subprocess.run([*git, "diff", "--name-only", pilot, head], capture_output=True, text=True)
    if diff.returncode != 0:
        return [f"git diff {pilot} {head} failed: {diff.stderr.strip()}"]
    other = [f for f in diff.stdout.splitlines() if f and f not in PILOT_TO_RUN]
    if other:
        return [f"the pilot ran on commit {pilot}, and between it and the run's {head} {', '.join(other)} changed, "
                f"not {' '.join(PILOT_TO_RUN)} alone"]
    return []


def gates(run_dir: Path, data: dict) -> list[str]:
    """Every registered reason not to compute verdicts but the placebo."""
    why = list(data["problems"])
    if not (run_dir / "RUN_COMPLETE").exists():
        why.append("the driver did not write RUN_COMPLETE")
    env = D.read_text(run_dir / "env.txt") or ""
    if not re.search(r"^pilot: 0 ", env, re.M) or "pilot" in run_dir.resolve().parts:
        why.append("env.txt does not record a run that is not a pilot")
    m = re.search(r"^run: (\S+) ", env, re.M)
    if not m or m.group(1) != RUN:
        why.append(f"env.txt names run {m.group(1) if m else None!r}, not {RUN}")
    pc = re.search(r"^positive control: pass \S+ pilot commit ([0-9a-f]{40}) run commit ([0-9a-f]{40})$", env, re.M)
    git = re.search(r"^git: ([0-9a-f]{40}) ", env, re.M)
    if not pc:
        why.append("env.txt records no passing positive control from a Phase G load pilot")
    elif not (git and git.group(1) == pc.group(2)):
        why.append(f"env.txt's positive control was required at commit {pc.group(2)}, the run's "
                   f"{git.group(1) if git else 'is not recorded'}")
    else:
        why += [f"env.txt's positive control: {x}" for x in pilot_commit_problems(pc.group(1), pc.group(2))]
    zg = data["man"].get("offsets_zeroed")
    if not re.search(r"^offsets_zeroed: yes ", env, re.M) or \
            f"crash gate and every check of the card in the run: bash bench/gpu_state.sh --expect-zeroed {zg}" \
            not in env:
        why.append("env.txt does not record the offsets zeroed and every check of the card as the zeroed one")
    if not (run_dir / "gpu_state_after.txt").exists():
        why.append("the clock-state check at the end of the run is not recorded")
    for f in ("OFFSETS_NOT_RESTORED", "STOPPED.txt"):
        if (run_dir / f).exists():
            why.append(f"the run has {f}")
    for f in sorted(run_dir.glob("*/HANG.json")) + sorted(run_dir.glob("*/DRIVER_GONE.json")):
        why.append(f"{f.parent.name} has {f.name}")
    return why


def ratio(x) -> str:
    return "-" if x is None else f"{math.exp(x):.4f}"


def row_of(c: dict) -> str:
    e = c["est"]
    lvl = f"{100 * e['level']:.2f} %"
    ci = f"{ratio(e['lo'])} to {ratio(e['hi'])}" if e["m"] is not None else "-"
    word = c["verdict"] if c.get("judged") else f"not judged: {c.get('why')}"
    return (f"| {c['family']} | {c['arm']} | {c['level']:,} | {len(e['docs'])} | {e.get('blocks', '-')} | "
            f"{ratio(e['m'])} | {ci} ({lvl}) | {D.fmt(e['df'], '.1f')} | {word} |")


def reading(run_dir: Path, data: dict) -> int:
    top = data["top"]
    attempts = data["attempts"]
    tab = table(attempts)
    out = left_out(tab)
    gd = Data(tab, out, top)
    why = gates(run_dir, data)
    counted = len(tab)
    print(f"# Phase G, {run_dir.name}: {counted} of {REPEATS * len(ARMS) * len(data['order'])} requests counted")
    for n in data["notes"]:
        print(f"- {n}")
    # what did not count, and the stopped-run rule
    print("\n## Requests")
    nc = [a for a in attempts if a["answered"] and not a["ok"]]
    for a in nc:
        print(f"- not counted: {a['round']} {a['arm']} rep{a['block']} {a['tag']} attempt {a['attempt']}: {a['why']}")
    common = common_reason(attempts)
    if common:
        why.append(f"{common[1]} of {common[2]} first attempts answered do not count for one reason, "
                   f"'{common[0]}' (Phase D's \"Stopped runs\", per request)")
    missing = [(a, b, t) for b in range(REPEATS) for a in ARMS for t in data["order"] if (a, b, t) not in tab]
    print(f"- requests with no counted attempt after both retry rounds: {len(missing)}"
          + (f" ({', '.join(f'{a} rep{b} {t}' for a, b, t in missing[:40])}{' ...' if len(missing) > 40 else ''})"
             if missing else ""))
    print(f"- (document, level) cells left out for a counted request with fewer than {MIN_TOKENS} tokens or an "
          f"end other than length or stop: {sorted(out) or 'none'}")
    for a in sorted(tab.values(), key=lambda x: (x["arm"], x["block"], x["tag"])):
        r = a["row"]
        dn, da = r.get("draft_n") or 0, r.get("draft_n_accepted") or 0
        if D.is_mtp(a["arm"]) and (dn == 0 or da / dn < COLLAPSE):
            print(f"- acceptance below {COLLAPSE} (counted, reported): {a['arm']} rep{a['block']} {a['tag']} {da}/{dn}")

    # crashes
    rule = crash_rule(attempts)
    failing = {a for a, r in rule.items() if r["failing"]}
    print("\n## Crashes")
    crashes = [a for a in attempts if a["crash"] is not None]
    for a in crashes:
        c = a["crash"]
        cls = crash_counts_as(c, a["arm"])
        others = [x["row"].get("prompt_ms") for x in tab.values() if x["arm"] == a["arm"] and x["tag"] == a["tag"]
                  and x["block"] != a["block"] and isinstance(x["row"].get("prompt_ms"), (int, float))]
        cross = (f"{c['t_request_s'] - max(others) / 1000:.1f} s" if others and
                 isinstance(c.get("t_request_s"), (int, float)) else "-")
        print(f"- {a['round']} {a['arm']} rep{a['block']} {a['doc']} {a['level']} attempt {a['attempt']} instance "
              f"{a['instance']}: class {cls or 'unreadable kernel log, left out of the baseline count'}"
              f"{'' if c.get('kernel_log_read') else ' (kernel log not read)'}, {c.get('error')}, at "
              f"{c.get('location')}, {D.fmt(c.get('t_request_s'), '.1f')} s from the request's start "
              f"(less the longest prompt time of this request in other blocks: {cross}), Xid lines "
              f"{c.get('xid_lines')}")
    print("\nBy arm, level and class (as counted):")
    for arm in ARMS:
        for lv in data["levels"]:
            n = {k: sum(1 for a in crashes if a["arm"] == arm and a["level"] == lv
                        and crash_counts_as(a["crash"], arm) == k) for k in ("P", "D", "O", None)}
            if any(n.values()):
                print(f"- {arm} {lv:,}: P {n['P']}, D {n['D']}, O {n['O']}, unreadable (baseline) {n[None]}")
    print("\n### The crash rule (D and O crashes, weighted by prompt tokens sent)")
    for arm, r in rule.items():
        print(f"- {arm}: {r['own']} own crashes against the baseline's {r['base']}; tokens {r['tokens']:,} against "
              f"{r['base_tokens']:,} (share {D.fmt(r['share'], '.4f')}); p {D.fmt(r['p'], '.4f')}: "
              f"{'FAILING' if r['failing'] else 'not failing'}"
              + (f"; {r['unreadable']} of its crashes had a kernel log that could not be read"
                 if r["unreadable"] else "")
              + ("; this verdict rests only on crashes whose kernel log could not be read"
                 if r["rests_on_unreadable"] else ""))
    print("\n### P crashes against the baseline's (described, not judged)")
    for (arm, lv), v in p_crashes(attempts, data["levels"]).items():
        print(f"- {arm} {'pooled' if lv is None else f'{lv:,}'}: {v['k']} against {v['kb']}, tokens {v['t']:,} "
              f"against {v['tb']:,}, p {D.fmt(v['p'], '.4f')}")
    xids = data["xids"]
    print(f"\nEvery Xid line in kernel.log: {'kernel.log not read' if xids is None else len(xids)}")
    for _, _, _, line in xids or []:
        print(f"    {line}")

    # the placebo and the gates
    plac = placebo(gd)
    print("\n## Placebo (the baseline's blocks in pairs, e at 98.75 %)")
    for lv, p in plac.items():
        e = p["est"]
        print(f"- {lv:,}: {len(e['docs'])} documents with two or more pairs; "
              + (f"{ratio(e['m'])}, {ratio(e['lo'])} to {ratio(e['hi'])}: "
                 f"{'contains 1' if p['passes'] else 'EXCLUDES 1'}" if p["computed"]
                 else "not computed: fewer than six documents, no verdicts at this level"))
    for lv in data["levels"]:
        vals, gone = gd.placebo(lv, e=False)
        e = estimate(vals, LEVEL4, gone, min_blocks=PLACEBO_MIN_PAIRS, min_docs=PLACEBO_MIN_DOCS)
        print(f"- described, the placebo d at {lv:,}: {ratio(e['m'])} ({ratio(e['lo'])} to {ratio(e['hi'])})")
    if any(p["fails"] for p in plac.values()):
        why.append("the placebo e excludes 1: the estimator's error terms do not hold for this run")
    gated = bool(why)

    comps = comparisons(gd)
    judge(comps, failing, plac, gated)
    if why:
        print("\nNo verdicts: " + "; ".join(why) + ".")
    print("\n## The four families and the positive control")
    print("| family | arm | level | documents | blocks | ratio | interval | df | verdict |")
    print("|---|---|---|---|---|---|---|---|---|")
    for c in comps:
        print(row_of(c))
    pos = [c for c in comps if c["family"] == "positive"]
    if not gated and not any(c["judged"] and c["verdict"] == "faster" for c in pos):
        print("\nNeither depth is shown faster than no speculation at 1,024: the positive control fails, and no "
              "decision is taken.")

    print("\n## Sensitivity analyses (no decision rests on them)")
    for name, (t2, o2) in sensitivity(tab, out).items():
        other = comparisons(Data(t2, o2, top))
        judge(other, failing, plac, gated)
        res = compare(comps, other)
        changed = [(c, s) for c, s in res if s != "same"]
        print(f"- {name}: {len(t2)} requests, {len(o2)} cells left out; "
              + ("; ".join(f"{c['family']} {c['arm']} {c['level']:,}: {s}" for c, s in changed)
                 if changed else ("every verdict the same" if res else "no verdicts to compare")))

    print("\n## Decision")
    pc_ok = any(c["judged"] and c["verdict"] == "faster" for c in pos)
    # no decision taken: depth 1 stays, unless it fails the crash rule ("Decision")
    default = ("depth 1 stays, labelled untested above 65,536 tokens" if MTP[0] not in failing else
               f"{MTP[0]} fails the crash rule, so depth 1 is not kept: requests of 65,536 tokens or more run "
               f"without speculation until a registered rerun; below 65,536, Phase A's depth 1")
    if gated:
        print(f"- no verdicts: {default}")
    elif not pc_ok:
        print(f"- the positive control did not show either depth faster at 1,024: no decision; {default}")
    else:
        dec, reason = decision(comps, top)
        if dec is None:
            print(f"- none can be taken ({reason}): {default}")
        else:
            print(f"- for requests of 65,536 tokens or more: {dec}; below 65,536, Phase A's depth 1")
    print("- measured with the card at stock clocks (both offsets at 0)")
    p_attempts = {}
    for a in attempts:
        if a["level"] is not None and a["level"] >= MID:
            k = p_attempts.setdefault(a["arm"], [0, 0])
            k[1] += 1
            k[0] += int(a["crash"] is not None and crash_counts_as(a["crash"], a["arm"]) == "P")
    for arm, (k, n) in sorted(p_attempts.items()):
        print(f"- P crashes per attempt at 65,536 and above, {arm}: {k} of {n}")

    print("\n## Predictions")
    for name, res in predictions(gd, comps, failing, gated):
        print(f"- {name}: {res}")
    models = model_values(data["ctx"])
    if models:
        by = {(c["family"], c["arm"], c["level"]): c for c in comps}
        for i, arm in enumerate(MTP, 1):
            for fam, key in (("question", ("e", i, MID)), ("question", ("e", i, top)), ("step", ("S", i))):
                lv = key[2] if fam == "question" else top
                c = by.get((fam, arm, lv))
                if c and c["est"]["m"] is not None:
                    print(f"- described: {arm} {fam} at {lv:,}: {ratio(c['est']['m'])}, nearest "
                          f"{nearest(models, key, math.exp(c['est']['m']))}")

    print("\n## Described, not judged")
    for arm in MTP:
        for lv in data["levels"]:
            vals, gone = gd.d(arm, BASE, lv)
            e = estimate(vals, LEVEL4, gone)
            ve, ge = gd.e(arm, BASE, lv)
            ee = estimate(ve, LEVEL4, ge)
            print(f"- {arm} at {lv:,}: d {ratio(e['m'])} ({ratio(e['lo'])} to {ratio(e['hi'])})"
                  + (f", e {ratio(ee['m'])} ({ratio(ee['lo'])} to {ratio(ee['hi'])})" if lv != SHORT else ""))
        def trend(p, b, a=arm):
            v = [gd.lr(x, b, p, lv) for x in (a, BASE) for lv in (top, 16384)]
            return None if None in v else (v[0] - v[1]) - (v[2] - v[3])
        vals, gone = build(trend, (top, 16384), out)
        e = estimate(vals, LEVEL4, gone)
        print(f"- {arm}: the trend from 16,384 to {top:,} (d there less d at 16,384): {ratio(e['m'])}")
    for lv in data["levels"]:
        vals, gone = gd.d(MTP[1], MTP[0], lv)
        e = estimate(vals, LEVEL4, gone)
        ve, ge = gd.e(MTP[1], MTP[0], lv)
        ee = estimate(ve, LEVEL4, ge)
        print(f"- depth 2 against depth 1 at {lv:,}: {ratio(e['m'])}; its change from 1,024: {ratio(ee['m'])}")
    pred = D.read_text(predictions_output(data["ctx"])) or ""
    phase_b = {int(x.replace(",", "")): r for x, r in
               re.findall(r"^\| ([0-9,]+) \| [0-9,]+ \| [0-9,]+ \| [0-9.]+ \| [0-9.]+ \| ([0-9.]+) \|$", pred, re.M)}
    for lv in data["levels"][1:]:
        vals, gone = gd.within(BASE, lv)
        e = estimate(vals, LEVEL4, gone)
        print(f"- the baseline's retention at {lv:,} against 1,024: {ratio(e['m'])}; from Phase B's f16 tg128 on "
              f"random token ids, with the offsets: {phase_b.get(lv, '-')}")
    for genre in ("book", "code"):
        keep = {k: a for k, a in tab.items() if data["meta"][a["tag"]]["genre"] == genre}
        g = Data(keep, out, top)
        parts = []
        for arm in MTP:
            for lv in (MID, top):
                d = [v for v in g.d(arm, BASE, lv)[0].values()]
                e = [v for v in g.e(arm, BASE, lv)[0].values()]
                parts.append(f"{arm} {lv:,} d {ratio(st.mean(d)) if d else '-'} e {ratio(st.mean(e)) if e else '-'}")
        print(f"- the {'books' if genre == 'book' else 'code documents'} (means over their requests): "
              + "; ".join(parts))
    return 1 if gated else 0


def main(argv: list[str]) -> int:
    if argv[:1] == ["--retries"]:
        if len(argv) != 3 or argv[1] not in ("1", "2"):
            print("usage: g_report.py --retries 1|2 RUN_DIR", file=sys.stderr)
            return 2
        try:
            for arm, b, tags in retries(Path(argv[2]), int(argv[1])):
                print(f"{arm} {b} {','.join(tags)}")
        except SystemExit as e:
            print(e, file=sys.stderr)
            return 1
        return 0
    if len(argv) != 1:
        print("usage: g_report.py RUN_DIR | --retries 1|2 RUN_DIR", file=sys.stderr)
        return 2
    run_dir = Path(argv[0])
    try:
        data = load(run_dir)
    except SystemExit as e:
        print(f"\nNo verdicts: {e}.")
        return 1
    return reading(run_dir, data)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
