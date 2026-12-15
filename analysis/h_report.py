"""Phase H's reading, as PREREGISTRATION.md fixes it (Phase H, "Rules" to
"Predictions").

    python3 analysis/h_report.py results/h1_<stamp>
    python3 analysis/h_report.py --retries N results/h1_<stamp>
        the requests bench/run_d.sh sends again in retry round N (1 after the
        square, 2 after the first round): one line per arm-run, `ARM BLOCK
        TAG,TAG,...`, the arm-run's requests with no counted attempt so far, in
        the prompt file's order. An arm-run whose round-N directory exists has
        run that round and is not listed again.

One square of six arms over six blocks: `baseline`, `spec-mtpe-n1` and
`spec-mtpe-n2` on the stock build, the same three with `-pr33778` on the #33778
build (bench/h_builds.py names both builds; analysis/d_report.py's `split_build`
reads the suffix). Each arm-run sends the 100 prompts of
bench/prompts/h_prompts.jsonl in the file's order, and a crash ends the request
it hit, not the arm-run (bench/retest_runner.py under BENCH_RESUME=on).

The estimator is analysis/g_report.py's (`estimate`) with prompts in place of
documents and no levels: the log ratio of two arms' requests for a prompt in one
block, averaged over the blocks where both counted, then over prompts, with
Phase A's prompt and block terms and Welch-Satterthwaite degrees of freedom
(a_report.combined). A prompt is kept with four blocks; a comparison is judged
with at most ten of the 100 prompts left out or short of blocks. The families,
Bonferroni within each:

- the known negative: `baseline-pr33778` against `baseline`, per block over
  prompts (the blocks-only interval of analysis/a_report.py's noise floor), its
  90 % interval within 0.99 to 1.01. Failed or not judged, it withholds the
  comparisons across builds (the #33778 effect and tokens a step) and the
  switch of build, and nothing else;
- the positive control: each MTP arm against its own build's baseline, 98.75 %;
  a depth is eligible on its build when its lower bound is above 1.01;
- the #33778 effect at depth N: per prompt and block, the log ratio of
  `spec-mtpe-nN-pr33778` to `baseline-pr33778` less that of `spec-mtpe-nN` to
  `baseline`, from blocks in which all four requests counted, 97.5 %;
- tokens a step, (n - 1) / (n - 1 - accepted) per request from the response,
  `spec-mtpe-nN-pr33778` against `spec-mtpe-nN`, 97.5 %;
- the choice: depth 1 against depth 2 on each build, one-sided 97.5 % upper
  bounds against 0.98.

The crash rule is analysis/g_report.py's `crash_rule`, run once per build on
that build's attempts, so that each MTP arm is tested against its own build's
baseline. Its weight is the prompt tokens each arm sent over all its attempts,
which the runner cannot know before a prompt is sent: under h100 it records
`prompt_tokens_sent` as None (0 for an attempt never sent). An answered request
counts its response's usage.prompt_tokens (else its timings' prompt_n, else its
log's count), fixed per prompt and template. A crashed attempt that was sent
counts, in this order: the usage.prompt_tokens of an answered request of the same
prompt and arm; the count its server's log gave for the request (`log_n_tokens`,
the `new prompt` line's n_tokens), when the log reached it; else its count is
unknown, and it counts the prompt's tokens as answered requests of other arms
give them (the same text under the same template, read by one tokenizer in both
builds), or nothing when no arm answered the prompt; the report notes each
unknown one and how it was counted. An attempt never sent counts nothing, as in
Phase G. A crash whose kernel log could not be read is O in an MTP arm and left
out of a baseline's count (g_report's rule, each build's baseline a baseline).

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
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import a_report as A  # noqa: E402
import d_report as D  # noqa: E402
import g_more as GM  # noqa: E402
import g_report as G  # noqa: E402


def _bench(name: str):
    spec = importlib.util.spec_from_file_location(f"h_report_{name}", ROOT / "bench" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


HB = _bench("h_builds")

RUN = "h1"
SEED = D.RUNS[RUN]["seed"]
ARMS = tuple(D.RUNS[RUN]["arms"])
REPEATS = D.RUNS[RUN]["repeats"]
STOCK = HB.STOCK
ALT = next(b for b in HB.BUILDS if b != STOCK)
BUILDS = (STOCK, ALT)


def arm_of(base: str, build: str) -> str:
    return base if build == STOCK else f"{base}-{build}"


BASE = {b: arm_of("baseline", b) for b in BUILDS}
MTP = {b: (arm_of("spec-mtpe-n1", b), arm_of("spec-mtpe-n2", b)) for b in BUILDS}
DEPTHS = (1, 2)
# the crash rule is g_report's on each build's attempts under their stock names
assert set(ARMS) == {*BASE.values(), *MTP[STOCK], *MTP[ALT]}
assert (G.BASE, G.MTP) == (BASE[STOCK], MTP[STOCK])
PROMPT_REL = "bench/prompts/h_prompts.jsonl"
PROMPT_FILE = ROOT / PROMPT_REL
ROUNDS = G.ROUNDS
MIN_TOKENS = A.MIN_TOKENS            # a request counts with at least 32 tokens, ended by length or stop
MAX_TOKENS = 512
MIN_BLOCKS = 4                       # blocks a prompt kept in a comparison needs
MAX_OUT = 10                         # prompts a judged comparison may lose, of 100
ALPHA = 0.05
KN_LEVEL = 0.90                      # the known negative: Phase A's noise floor, blocks only
KN_LO, KN_HI = math.log(1 - A.NOISE_BOUND), math.log(1 + A.NOISE_BOUND)
POS_LEVEL = 1 - ALPHA / 4            # four MTP arms against their own build's baseline
EFFECT_LEVEL = 1 - ALPHA / 2         # depths 1 and 2
TOKENS_LEVEL = 1 - ALPHA / 2         # depths 1 and 2
CHOICE_LEVEL = G.one_sided(1 - ALPHA / 2)   # one-sided 97.5 %, Bonferroni over the two builds
WORTH_IT = A.WORTH_IT                # log 1.01: eligibility
NEAR_BEST = A.NEAR_BEST              # log 0.98: the choice
COLLAPSE = D.COLLAPSE
CPUS = G.CPUS
# the families whose comparisons are across builds: no verdict when the known negative fails or is not judged
CROSS = ("effect", "tokens")


# ---- the registration ---------------------------------------------------------------
def section() -> str:
    """Phase H's section, its lines joined, as bench/run_d.sh joins them (HREG)."""
    try:
        return HB.joined(HB.phase_h_section(D.read_text(ROOT / "PREREGISTRATION.md") or ""))
    except HB.RecordError:
        return ""


def registered_prompt_sha() -> str | None:
    """`bench/prompts/h_prompts.jsonl`, sha256 `<hex>`: exactly once in Phase H's section."""
    got = re.findall(r"`bench/prompts/h_prompts\.jsonl`, sha256 `([0-9a-f]{64})`", section())
    return got[0] if len(got) == 1 else None


def registered_record_sha() -> str | None:
    try:
        return HB.registered_record_sha(D.read_text(ROOT / "PREREGISTRATION.md") or "")
    except HB.RecordError:
        return None


def registered_limit() -> int | None:
    """The hang's limit as bench/run_d.sh reads it: the last backticked
    `BENCH_REQUEST_LIMITS=all:S`, else the registered sentence once; any other
    mention of the variable gives none."""
    reg = section()
    named = reg.count("BENCH_REQUEST_LIMITS")
    lines = re.findall(r"`BENCH_REQUEST_LIMITS=all:([0-9]+)`", reg)
    if named != len(lines):
        return None
    if lines:
        return int(lines[-1])
    said = re.findall(r"A request unanswered within ([0-9]+) s while its server lives is a hang", reg)
    return int(said[0]) if len(said) == 1 else None


def registered_ranges() -> dict:
    """Predictions 3 to 5's ranges, read from the registration's text."""
    reg = section()
    out = {}
    m = re.search(r"`spec-mtpe-n1` and `spec-mtpe-n1-pr33778` ([0-9.]+) to ([0-9.]+), `spec-mtpe-n2` ([0-9.]+) to "
                  r"([0-9.]+), `spec-mtpe-n2-pr33778` ([0-9.]+) to ([0-9.]+)\.", reg)
    if m:
        v = [float(x) for x in m.groups()]
        out[3] = {MTP[STOCK][0]: (v[0], v[1]), MTP[ALT][0]: (v[0], v[1]), MTP[STOCK][1]: (v[2], v[3]),
                  MTP[ALT][1]: (v[4], v[5])}
    for n, k in ((1, 4), (2, 5)):
        m = re.search(rf"#33778 at depth {n}: tokens a step and the #33778 effect on the decode rate round to "
                      rf"([0-9.]+) to ([0-9.]+)\.", reg)
        if m:
            out[k] = (float(m.group(1)), float(m.group(2)))
    return out


def prompt_meta(path: Path = PROMPT_FILE) -> tuple[list[str], dict]:
    """The prompt file's tags in its order, and each one's kind."""
    raw = path.read_bytes()
    lines = raw.split(b"\n")
    if lines and lines[-1] == b"":
        lines.pop()
    order, meta = [], {}
    for ln in lines:
        rec = json.loads(ln)
        order.append(rec["tag"])
        meta[rec["tag"]] = {"kind": rec.get("kind")}
    return order, meta


def read_builds() -> tuple[dict | None, str | None]:
    """(the builds bench/h_builds.py reads from the registered record, why not)."""
    sha = registered_record_sha()
    if sha is None:
        return None, "Phase H's section gives the builds' record's sha256 other than once"
    try:
        return HB.read_record(sha, ROOT), None
    except HB.RecordError as e:
        return None, f"bench/h_builds.py refuses the builds' record: {e}"


def expected(builds: dict) -> dict:
    """What the runner records of each build when it is the record's."""
    return {b: {"commit": builds[b]["commit"], "server_sha256": builds[b]["files"]["llama-server"],
                "lib_sha256": HB.expected_lib_hashes(builds[b])} for b in BUILDS}


# ---- one server, one request --------------------------------------------------------
def h_argv(man: dict, arm: str) -> list[str]:
    """The server's whole argv: Phase A's (d_report.argv_of) on the arm's own
    build's binary, from the manifest's map by build."""
    return D.argv_of(man, arm)


def server_problem(srv: dict, arm: str, man: dict, want: dict | None, mapped0) -> str | None:
    """Why a server's answered requests do not count, or None: its own build's
    commit and libraries (`want`, from the record), the objects its build's first
    server mapped, Phase A's argv on its build's binary, and Phase E's MTP checks."""
    b = D.build_of(arm)
    ident = srv.get("server_identity") or {}
    got = ident.get("commit") or ""
    if want is None:
        return "the builds' record could not be read"
    if not (len(got) >= 7 and want[b]["commit"].startswith(got)):
        return f"its server log names commit {got!r}, not the {b} build's {want[b]['commit'][:9]}"
    if Path(ident.get("model_path") or "").name != Path(man.get("target") or "?").name:
        return f"its server loaded {ident.get('model_path')!r}"
    if srv.get("server_lib_sha256") != want[b]["lib_sha256"]:
        return f"its shared libraries are not the {b} build's record's"
    if mapped0 is not None and D.mapped_sig(srv) != mapped0:
        return f"its server mapped other shared objects than the run's first {b} server"
    if srv.get("argv") != h_argv(man, arm):
        return "its argv differs from the registration"
    env = srv.get("server_env")
    got_env = ({k: v for k, v in env.items() if k.startswith(D.F_ENV_PREFIXES)}
               if isinstance(env, dict) and "error" not in env else env)
    if got_env != D.env_of(arm):
        return f"its server's environment shows {got_env!r}, not {D.env_of(arm)!r}"
    if srv.get("cpus_allowed") not in CPUS:
        return f"its server ran on vCPUs {srv.get('cpus_allowed')}"
    facts = srv.get("server_log_facts")
    if not isinstance(facts, dict):
        return "no facts read from its server log"
    if (facts.get("n_slots"), facts.get("n_ctx_slot")) != (1, D.CTX):
        return f"its log shows n_slots {facts.get('n_slots')} and n_ctx_slot {facts.get('n_ctx_slot')}, not 1 and {D.CTX}"
    if D.is_mtp(arm):
        if not (facts.get("spec_started") and facts.get("spec_stats_types") == ["draft-mtp"]):
            return "its log does not show draft-mtp starting"
        p = facts.get("spec_params") or {}
        need = {**D.PARAMS[D.stem(arm)], "backend_sampling": 1}
        bad = {k: p.get(k) for k, v in need.items() if D._num(p.get(k)) != v}
        if bad:
            return f"its log shows parameters {bad}, not the registered {need}"
    elif facts.get("spec_lines"):
        return "a baseline whose log shows speculation lines"
    return None


def row_problem(row: dict, meta: dict) -> str | None:
    """Why an answered request does not count, its server aside, or None."""
    if row.get("tag") not in meta:
        return f"{row.get('tag')} is not a registered request"
    if row.get("degrade_lines") is None:
        return "its part of the server log was not read"
    if row["degrade_lines"] > 0:
        return "a `Drafts may degrade` line inside it"
    if not ((row.get("predicted_n") or 0) > 0 and (row.get("predicted_ms") or 0) > 0):
        return "a request with no tokens or no decode time"
    return None


def stock_named(x: dict) -> dict:
    """An attempt under its arm's name on the stock build, for g_report's rules."""
    return dict(x, arm=D.split_build(x["arm"])[0])


# ---- the run ------------------------------------------------------------------------
def material_problems(man: dict, where: str, want: dict | None, tree: str | None, reg_prompt: str | None,
                      reg_record: str | None) -> list[str]:
    """Where a manifest's prompt file or builds are not the registered ones."""
    out = []
    if man.get("prompt_file_sha256") != reg_prompt:
        out.append(f"{where} ran the prompt file of sha256 {man.get('prompt_file_sha256')!r}, the registration "
                   f"{reg_prompt!r}")
    if man.get("build_record") != {"path": HB.RECORD_REL, "sha256": reg_record}:
        out.append(f"{where} read the builds' record {man.get('build_record')!r}, not the registered one")
    if want is None:
        return out
    if man.get("build_expect") != want:
        out.append(f"{where} held its servers to other builds than the record's")
    if man.get("build_tree") != tree:
        out.append(f"{where} names the #33778 tree {man.get('build_tree')!r}, not the record's")
    if man.get("server_sha256") != {b: want[b]["server_sha256"] for b in BUILDS}:
        out.append(f"{where} hashed llama-server as {man.get('server_sha256')!r}, not the record's")
    if man.get("server_lib_sha256") != {b: want[b]["lib_sha256"] for b in BUILDS}:
        out.append(f"{where} hashed other libraries than the record's when it started")
    return out


def manifest_problems(man: dict, where: str, order: list[str], arms: list[str], limit: int | None,
                      square: bool, block: int | None = None) -> list[str]:
    """Every field of a manifest that differs from the registered run, the prompt
    file and the builds aside (`material_problems`)."""
    want = {k: v for k, v in A.MANIFEST.items() if k not in ("prompt_set_sha256", "n_prompts", "prompt_set")}
    sb = man.get("server_bin") if isinstance(man.get("server_bin"), dict) else {}
    want.update({"prompt_set": "h100", "ctx": str(D.CTX), "common_args": list(A.COMMON), "hardcap_suffix": None,
                 "arms": {a: D.flags_of(a) for a in arms}, "arm_concurrency": {a: 1 for a in arms},
                 "arm_ctx": {a: str(D.CTX) for a in arms}, "load_pilot": False, "port": D.PORT, "kv": "q8_0",
                 "resume": True, "graph_debug": False, "pilot_set": None, "registered_tags": order,
                 "prompt_file": PROMPT_REL, "bin_suffix": f"-{ALT}",
                 "arm_build": {a: D.build_of(a) for a in arms},
                 "arm_server_bin": {a: sb.get(D.build_of(a)) for a in arms},
                 "request_limits": {"all": limit} if limit is not None else "a registered limit"})
    if square:
        want.update({"schedule_seed": SEED, "order_mode": "williams", "repeats": REPEATS, "only_tags": None,
                     "block": None, "n_prompts": len(order)})
    else:
        want.update({"order_mode": "cyclic", "repeats": 1, "block": block})
    out = [f"{where} manifest {k} is {man.get(k)!r}, the registration {v!r}" for k, v in want.items()
           if man.get(k) != v]
    if set(sb) != set(BUILDS):
        out.append(f"{where} manifest server_bin is {man.get('server_bin')!r}, not one binary for each of {BUILDS}")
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


def as_run(builds: dict, man: dict) -> dict:
    """The builds with the stock build's directory the run recorded (its manifest's `server_bin`), not the one
    bench/h_builds.py places under this checkout: the two are the same only when the checkout stands where the
    run's did, and the servers' mapped objects are read against the directory they were loaded from."""
    sb = man.get("server_bin") if isinstance(man.get("server_bin"), dict) else {}
    if not isinstance(sb.get(STOCK), str):
        return builds
    return {**builds, STOCK: {**builds[STOCK], "bindir": str(Path(sb[STOCK]).parent)}}


def outside(sig: dict, builds: dict) -> dict:
    """What a server mapped outside both builds' directories."""
    dirs = tuple(str(Path(builds[b]["bindir"])) + "/" for b in BUILDS)
    return {p: h for p, h in sig.items() if not p.startswith(dirs)}


def attempt_tokens(attempts: list[dict], notes: list[str]) -> None:
    """Each attempt's prompt tokens sent, as the module's docstring says."""
    same_arm: dict = {}         # (arm, tag) -> an answered request's prompt tokens
    any_arm: dict = {}          # tag -> every answered request's
    for a in attempts:
        if not a["answered"]:
            continue
        r = a["row"]
        n = None
        for x in ((r.get("usage") or {}).get("prompt_tokens"), r.get("usage_prompt_tokens"),
                  (r.get("timings") or {}).get("prompt_n"), r.get("prompt_n"), r.get("log_n_tokens")):
            if isinstance(x, int):
                n = x
                break
        a["tokens"] = n if n is not None else 0
        if n is None:
            notes.append(f"{a['round']} {a['arm']} rep{a['block']} {a['tag']} attempt {a['attempt']}: its response "
                         f"gives no prompt tokens, so it weighs none in the crash rule")
            continue
        same_arm.setdefault((a["arm"], a["tag"]), n)
        any_arm.setdefault(a["tag"], []).append(n)
    for a in attempts:
        if a["answered"]:
            continue
        c = a["crash"]
        n = c.get("log_n_tokens")
        where = f"{a['round']} {a['arm']} rep{a['block']} {a['tag']} attempt {a['attempt']}"
        if not c.get("sent"):
            a["tokens"] = 0
        elif (a["arm"], a["tag"]) in same_arm:
            a["tokens"] = same_arm[(a["arm"], a["tag"])]
        elif isinstance(n, int):
            a["tokens"] = n
        elif any_arm.get(a["tag"]):
            a["tokens"] = Counter(any_arm[a["tag"]]).most_common(1)[0][0]
            notes.append(f"{where}: its prompt tokens are unknown (no answered request of this prompt and arm, no "
                         f"count in its log); counted as other arms' answered requests of the prompt give them, "
                         f"{a['tokens']}")
        else:
            a["tokens"] = 0
            notes.append(f"{where}: its prompt tokens are unknown and no arm answered this prompt, so its crash "
                         f"weighs no tokens in the crash rule")


def load(run_dir: Path) -> dict:
    """Every attempt of every request, each marked counted or not, with the run's
    problems; SystemExit when the square's manifest cannot be read."""
    problems, material, notes = [], [], []
    man = D.read_json(run_dir / "sq1" / "manifest.json")
    if not isinstance(man, dict):
        raise SystemExit(f"{run_dir}/sq1/manifest.json is missing or not JSON")
    order, meta = prompt_meta()
    reg_prompt, reg_record = registered_prompt_sha(), registered_record_sha()
    if reg_prompt is None:
        material.append("Phase H's section gives the prompt file's sha256 other than once")
    if hashlib.sha256(PROMPT_FILE.read_bytes()).hexdigest() != reg_prompt:
        material.append(f"{PROMPT_REL} in this tree is not the registered file")
    builds, why = read_builds()
    if builds is not None:
        builds = as_run(builds, man)
    want = expected(builds) if builds is not None else None
    tree = builds[ALT].get("tree") if builds is not None else None
    if builds is None:
        material.append(why)
    limit = registered_limit()
    if limit is None:
        problems.append("Phase H's section gives no single request limit")
    problems += manifest_problems(man, "sq1", order, list(ARMS), limit, square=True)
    material += material_problems(man, "sq1", want, tree, reg_prompt, reg_record)
    if man.get("runner_sha256") != hashlib.sha256((ROOT / "bench" / "retest_runner.py").read_bytes()).hexdigest():
        notes.append("the runner that ran is not byte-identical to bench/retest_runner.py in this tree")
    records = {}
    for rnd in ROUNDS:
        for b in range(REPEATS):
            for arm in ARMS:
                f = G.record_path(run_dir, rnd, arm, b)
                if rnd != "sq1" and not f.parent.exists():
                    continue
                res = D.read_json(f)
                if rnd != "sq1":
                    rman = D.read_json(f.parent / "manifest.json") or {}
                    problems += manifest_problems(rman, f.parent.name, order, [arm], limit, square=False, block=b)
                    material += material_problems(rman, f.parent.name, want, tree, reg_prompt, reg_record)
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
    # what each build's first server mapped, the reference for that build's servers
    first = [(b, a) for b, row in enumerate(man.get("schedule") or []) for a in row]
    mapped0 = {}
    for bd in BUILDS:
        mapped0[bd] = next((D.mapped_sig(s) for b, a in first if D.build_of(a) == bd
                            for s in (records.get(("sq1", a, b)) or {}).get("servers") or []
                            if "error" not in D.mapped_sig(s)), None)
        if mapped0[bd] is None:
            problems.append(f"no {bd} server records what it mapped, so the libraries in use are unchecked")
    if builds is not None and None not in mapped0.values() and \
            outside(mapped0[STOCK], builds) != outside(mapped0[ALT], builds):
        problems.append("the two builds' first servers mapped different objects outside their build directories")
    attempts = []
    for (rnd, arm, b), res in records.items():
        servers = {s.get("instance"): s for s in res.get("servers") or []}
        why_srv = {k: server_problem(s, arm, man, want, mapped0[D.build_of(arm)]) for k, s in servers.items()}
        for r in res.get("rows") or []:
            k = r.get("server_instance")
            why = (f"no record of its server instance {k}" if k not in servers else why_srv[k]) or row_problem(r, meta)
            attempts.append({"round": rnd, "arm": arm, "block": b, "tag": r.get("tag"),
                             "kind": (meta.get(r.get("tag")) or {}).get("kind"), "level": None,
                             "attempt": r.get("attempt"), "instance": k, "since_ready_s": r.get("since_ready_s"),
                             "answered": True, "row": r, "crash": None, "ok": why is None, "why": why or ""})
        for c in res["crashed"]:
            cls = G.crash_class(c.get("xid_codes"), bool(c.get("n4_checkpoint"))) if c.get("kernel_log_read") else "O"
            if c.get("class") != cls:
                notes.append(f"{rnd} {arm} rep{b} {c.get('tag')} attempt {c.get('attempt')}: the runner classed its "
                             f"crash {c.get('class')}, its kernel log and server log give {cls}")
            attempts.append({"round": rnd, "arm": arm, "block": b, "tag": c.get("tag"),
                             "kind": (meta.get(c.get("tag")) or {}).get("kind"), "level": None,
                             "attempt": c.get("attempt"), "instance": c.get("server_instance"),
                             "since_ready_s": c.get("since_ready_s"), "answered": False, "row": None, "crash": c,
                             "ok": False, "why": "crashed"})
    attempt_tokens(attempts, notes)
    return {"man": man, "order": order, "meta": meta, "problems": problems + material, "material": material,
            "notes": notes, "attempts": attempts, "records": records, "builds": builds,
            "xids": D.kernel_xids(run_dir)}


def table(attempts: list[dict], rounds=ROUNDS) -> dict:
    """(arm, block, tag) -> the counted answered attempt, the first in round order."""
    return G.table(attempts, rounds)


def left_out(tab: dict) -> set:
    """Prompts for which a counted request generated fewer than 32 tokens or ended
    other than by length or stop: out of every comparison."""
    return {a["tag"] for a in tab.values()
            if a["row"]["predicted_n"] < MIN_TOKENS or a["row"].get("finish_reason") not in ("length", "stop")}


def common_reason(attempts: list[dict]):
    """g_report's rule, a baseline of either build a baseline."""
    return G.common_reason([stock_named(a) for a in attempts])


def retries(run_dir: Path, n: int) -> list[tuple[str, int, list[str]]]:
    """(arm, block, tags) for retry round n: each arm-run's requests with no counted
    attempt in the rounds before it, in the prompt file's order."""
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
class Data:
    """The counted requests of a reading: rows by (arm, block, tag), prompts left out."""

    def __init__(self, tab: dict, out: set, order: list[str]):
        self.tab, self.out, self.order = tab, out, list(order)

    def lr(self, arm, b, p):
        a = self.tab.get((arm, b, p))
        return G.lr(a) if a else None

    def tps(self, arm, b, p):
        """log tokens a step, (n - 1) / (n - 1 - accepted), from the response."""
        a = self.tab.get((arm, b, p))
        if not a:
            return None
        r = a["row"]
        acc = r.get("draft_n_accepted")
        n = r.get("predicted_n") or 0
        if not isinstance(acc, int) or n < 2 or n - 1 - acc <= 0:
            return None
        return math.log((n - 1) / (n - 1 - acc))

    def build(self, fn) -> tuple[dict, list[str]]:
        """{(prompt, block): value} over the prompts not left out, and those left out."""
        vals, gone = {}, []
        for p in self.order:
            if p in self.out:
                gone.append(p)
                continue
            for b in range(REPEATS):
                v = fn(p, b)
                if v is not None:
                    vals[(p, b)] = v
        return vals, gone

    def d(self, arm, ref):
        """arm against ref, log decode rate, per (prompt, block)."""
        def f(p, b):
            x, y = self.lr(arm, b, p), self.lr(ref, b, p)
            return x - y if x is not None and y is not None else None
        return self.build(f)

    def effect(self, depth: int):
        """The #33778 effect at a depth: the #33778 build's MTP arm against its
        baseline less the stock build's, per (prompt, block) with all four counted."""
        i = DEPTHS.index(depth)

        def f(p, b):
            v = [self.lr(a, b, p) for a in (MTP[ALT][i], BASE[ALT], MTP[STOCK][i], BASE[STOCK])]
            return (v[0] - v[1]) - (v[2] - v[3]) if None not in v else None
        return self.build(f)

    def tokens(self, arm, ref):
        """arm against ref, log tokens a step, per (prompt, block)."""
        def f(p, b):
            x, y = self.tps(arm, b, p), self.tps(ref, b, p)
            return x - y if x is not None and y is not None else None
        return self.build(f)


def estimate(vals: dict, level: float, gone, order: list[str]) -> dict:
    """g_report's estimator over prompts: four blocks a prompt, judged with at most
    ten of the prompts left out or short."""
    return G.estimate(vals, level, gone, min_blocks=MIN_BLOCKS, min_docs=len(order) - MAX_OUT, units=tuple(order))


def known_negative_est(vals: dict, gone, order: list[str]) -> dict:
    """The known negative: the per-block means over the kept prompts, and their
    blocks-only 90 % interval, as analysis/a_report.py's noise floor."""
    est = estimate(vals, KN_LEVEL, gone, order)
    pb = est.get("pb") or []
    if est["m"] is None or len(pb) < 2:
        est.update(judged=False, m=None, lo=None, hi=None, se=None, df=None)
        return est
    m = st.mean(pb)
    se = st.stdev(pb) / math.sqrt(len(pb))
    lo, hi = A.interval(m, se, len(pb) - 1, KN_LEVEL)
    est.update(m=m, se=se, df=len(pb) - 1, lo=lo, hi=hi)
    return est


def comparisons(data: Data) -> list[dict]:
    """Every registered comparison, estimated, in the families' order."""
    o = data.order
    out = []
    vals, gone = data.d(BASE[ALT], BASE[STOCK])
    out.append({"family": "known negative", "arm": f"{BASE[ALT]} against {BASE[STOCK]}",
                "arms": (BASE[ALT], BASE[STOCK]), "build": None, "depth": None,
                "est": known_negative_est(vals, gone, o)})
    for b in BUILDS:
        for i, arm in enumerate(MTP[b]):
            vals, gone = data.d(arm, BASE[b])
            out.append({"family": "positive", "arm": arm, "arms": (arm,), "build": b, "depth": DEPTHS[i],
                        "est": estimate(vals, POS_LEVEL, gone, o)})
    for i, n in enumerate(DEPTHS):
        vals, gone = data.effect(n)
        out.append({"family": "effect", "arm": f"depth {n}", "arms": (MTP[ALT][i], MTP[STOCK][i]), "build": None,
                    "depth": n, "est": estimate(vals, EFFECT_LEVEL, gone, o)})
    for i, n in enumerate(DEPTHS):
        vals, gone = data.tokens(MTP[ALT][i], MTP[STOCK][i])
        out.append({"family": "tokens", "arm": f"{MTP[ALT][i]} against {MTP[STOCK][i]}",
                    "arms": (MTP[ALT][i], MTP[STOCK][i]), "build": None, "depth": n,
                    "est": estimate(vals, TOKENS_LEVEL, gone, o)})
    for b in BUILDS:
        vals, gone = data.d(MTP[b][0], MTP[b][1])
        out.append({"family": "choice", "arm": f"{MTP[b][0]} against {MTP[b][1]}", "arms": MTP[b], "build": b,
                    "depth": None, "est": estimate(vals, CHOICE_LEVEL, gone, o)})
    return out


def verdict(family: str, est: dict) -> str:
    if family == "known negative":
        return "within 0.99 to 1.01" if est["lo"] >= KN_LO and est["hi"] <= KN_HI else "not within 0.99 to 1.01"
    if family == "positive":
        return "faster" if est["lo"] > 0 else "not shown faster"
    if family == "effect":
        return "faster" if est["lo"] > 0 else "slower" if est["hi"] < 0 else "not shown either way"
    if family == "tokens":
        return "higher" if est["lo"] > 0 else "lower" if est["hi"] < 0 else "not shown either way"
    if family == "choice":
        return G.verdict("choice", est)
    raise ValueError(family)


def kn_state(comps: list[dict]) -> str:
    """'holds', 'fails' or 'not judged': the known negative on its data, whatever the gates."""
    c = next(c for c in comps if c["family"] == "known negative")
    if not c["est"]["judged"]:
        return "not judged"
    return "holds" if verdict("known negative", c["est"]) == "within 0.99 to 1.01" else "fails"


def judge(comps: list[dict], failing: set, gated: bool) -> str:
    """Each comparison's verdict, or why it has none: the run's gates, the known
    negative for the comparisons across builds, an arm failing the crash rule, or
    too few prompts. Returns the known negative's state."""
    kn = kn_state(comps)
    for c in comps:
        why = None
        if gated:
            why = "no verdicts in this run"
        elif c["family"] in CROSS and kn != "holds":
            why = f"the known negative {'fails' if kn == 'fails' else 'is not judged'}: no verdicts across builds"
        elif any(a in failing for a in c["arms"]):
            why = f"{', '.join(a for a in c['arms'] if a in failing)} failing the crash rule"
        elif not c["est"]["judged"]:
            e = c["est"]
            why = (f"{len(e['docs'])} prompts kept ({len(e['gone'])} left out, {len(e['short'])} short of "
                   f"{MIN_BLOCKS} blocks)")
        c["judged"] = why is None
        c["why"] = why
        c["verdict"] = verdict(c["family"], c["est"]) if why is None else None
    return kn


# ---- crashes ------------------------------------------------------------------------
def crash_rule(attempts: list[dict]) -> dict:
    """Per MTP arm: g_report's crash rule on its own build's attempts alone, so that
    it is tested against its own build's baseline."""
    out = {}
    for bd in BUILDS:
        mine = [stock_named(x) for x in attempts if D.build_of(x["arm"]) == bd]
        for arm, r in G.crash_rule(mine).items():
            out[arm_of(arm, bd)] = {**r, "against": BASE[bd]}
    return out


def crash_counts_as(c: dict, arm: str) -> str | None:
    return G.crash_counts_as(c, D.split_build(arm)[0])


# ---- the decision -------------------------------------------------------------------
def by_key(comps: list[dict]) -> dict:
    return {(c["family"], c["arm"]): c for c in comps}


def setting(comps: list[dict], build: str, failing: set) -> str:
    """Phase A's rule on one build: a choice not judged, or with an arm failing the
    crash rule, reads as not shown; a depth not judged or failing is not eligible."""
    by = by_key(comps)
    ch = by[("choice", f"{MTP[build][0]} against {MTP[build][1]}")]
    shown = ch["judged"] and ch["verdict"] == "depth 1 more than 2 % slower" and not set(MTP[build]) & failing

    def eligible(i):
        c = by[("positive", MTP[build][i])]
        return c["judged"] and MTP[build][i] not in failing and c["est"]["lo"] > WORTH_IT
    if shown:
        return "depth 2" if eligible(1) else "depth 1" if eligible(0) else "no speculation"
    return "depth 1" if eligible(0) else "depth 2" if eligible(1) else "no speculation"


def decision(comps: list[dict], failing: set, gated: bool, kn: str) -> dict:
    """The registered decision: the build and setting later phases use, and what
    the README must say."""
    by = by_key(comps)
    out = {"taken": False, "build": STOCK, "setting": None, "settings": {}, "readme": [], "why": ""}
    stock_faster = any(by[("positive", a)]["judged"] and by[("positive", a)]["verdict"] == "faster"
                       for a in MTP[STOCK])
    if gated or not stock_faster:
        out["why"] = "no verdicts in this run" if gated else "neither stock MTP arm is shown faster than no speculation"
        if MTP[STOCK][0] in failing:
            out["setting"] = "no speculation"
            out["readme"].append(f"Later phases run without speculation until a registered rerun: {MTP[STOCK][0]} "
                                 f"fails the crash rule in Phase H, and no decision was taken ({out['why']}).")
        else:
            out["setting"] = "depth 1"
        return out
    out["taken"] = True
    out["settings"] = {b: setting(comps, b, failing) for b in BUILDS}
    eff = [by[("effect", f"depth {n}")] for n in DEPTHS]
    faster = any(c["judged"] and c["verdict"] == "faster" for c in eff)
    slower = any(c["judged"] and c["verdict"] == "slower" for c in eff)
    switch = (kn == "holds" and faster and not slower and not set(MTP[ALT]) & failing
              and out["settings"][ALT] != "no speculation")
    out["build"] = ALT if switch else STOCK
    out["setting"] = out["settings"][out["build"]]
    if switch:
        out["readme"].append("Requests of 65,536 tokens or more keep Phase G's depth 1, and phases with thinking off "
                             "or requests in flight keep depth 1, as Phase E decided; those depths were chosen on the "
                             "stock build, and run here on the #33778 build.")
    elif out["setting"] == "no speculation":
        # the registered reasons, each that applies: a depth not failing the crash
        # rule was not eligible, and the arms that failed it
        bad = [a for a in MTP[STOCK] if a in failing]
        why = (["MTP was not shown more than 1 % faster on these prompts on this host, on the stock build"]
               if len(bad) < len(MTP[STOCK]) else []) + ([f"{', '.join(bad)} failed the crash rule"] if bad else [])
        out["readme"].append(f"Later phases run without speculation: {'; '.join(why)}.")
    return out


# ---- predictions --------------------------------------------------------------------
def predictions(comps: list[dict], failing: set, gated: bool, kn: str, material: list[str]) -> list[tuple[str, str]]:
    """Each registered prediction scored: (statement, outcome). A prediction is not
    scored when a comparison it uses has no verdict or an arm it involves fails the
    crash rule; in a run without verdicts prediction 1 alone is scored, on the
    known negative's interval, when it was judged and the run's prompt file and
    #33778 build are the registered ones."""
    by = by_key(comps)
    rng = registered_ranges()
    out = []
    kc = by[("known negative", f"{BASE[ALT]} against {BASE[STOCK]}")]
    e = kc["est"]
    name = "1. the known negative holds: the two baselines' 90 % interval within 0.99 to 1.01"
    if not gated:
        res = ("hit" if kc["verdict"] == "within 0.99 to 1.01" else "miss") if kc["judged"] else \
            f"not scored: {kc['why']}"
    elif e["judged"] and not material:
        res = "hit" if kn == "holds" else "miss"
    else:
        res = ("not scored: no verdicts in this run, and the run's prompt file or #33778 build is not the "
               "registered one" if e["judged"] else "not scored: the known negative is not judged")
    if e["m"] is not None and res.startswith(("hit", "miss")):
        res += f" ({G.ratio(e['m'])}, {G.ratio(e['lo'])} to {G.ratio(e['hi'])})"
    out.append((name, res))

    def scored(name, cs, test):
        if gated:
            return name, "not scored: no verdicts in this run"
        if any(a in failing for c in cs for a in c["arms"]):
            return name, "not scored: an arm failing the crash rule"
        if any(not c["judged"] for c in cs):
            return name, "not scored: " + "; ".join(sorted({c["why"] for c in cs if not c["judged"]}))
        return name, "hit" if all(test(c) for c in cs) else "miss"
    pos = [by[("positive", a)] for b in BUILDS for a in MTP[b]]
    out.append(scored("2. every MTP arm faster than its own build's baseline", pos,
                      lambda c: c["verdict"] == "faster"))
    r3 = rng.get(3)
    if r3 is None:
        out.append(("3. ratios to their own build's baseline", "not scored: the registration's ranges not read"))
    else:
        name, res = scored("3. ratios to their own build's baseline, rounded to two decimals, in "
                           + ", ".join(f"{c['arm']} {r3[c['arm']][0]:.2f} to {r3[c['arm']][1]:.2f}" for c in pos),
                           pos, lambda c: D.rounds_within(math.exp(c["est"]["m"]), r3[c["arm"]]))
        if res in ("hit", "miss"):
            res += " (" + ", ".join(f"{c['arm']} {D.round2(math.exp(c['est']['m']))}" for c in pos) + ")"
        out.append((name, res))
    for n, k in zip(DEPTHS, (4, 5)):
        cs = [by[("tokens", f"{MTP[ALT][n - 1]} against {MTP[STOCK][n - 1]}")], by[("effect", f"depth {n}")]]
        r = rng.get(k)
        if r is None:
            out.append((f"{k}. #33778 at depth {n}", "not scored: the registration's range not read"))
            continue
        name, res = scored(f"{k}. #33778 at depth {n}: tokens a step and the #33778 effect round to {r[0]:.2f} to {r[1]:.2f}",
                           cs, lambda c: D.rounds_within(math.exp(c["est"]["m"]), r))
        if res in ("hit", "miss"):
            res += f" ({D.round2(math.exp(cs[0]['est']['m']))}, {D.round2(math.exp(cs[1]['est']['m']))})"
        out.append((name, res))
    ch = [by[("choice", f"{MTP[b][0]} against {MTP[b][1]}")] for b in BUILDS]
    out.append(scored("6. on each build depth 1 shown more than 2 % slower than depth 2 (the choice alone)", ch,
                      lambda c: c["verdict"] == "depth 1 more than 2 % slower"))
    return out


# ---- the report ---------------------------------------------------------------------
def gates(run_dir: Path, data: dict) -> list[str]:
    """Every registered reason not to compute verdicts."""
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
        why.append("env.txt records no passing positive control from a Phase H load pilot")
    elif not (git and git.group(1) == pc.group(2)):
        why.append(f"env.txt's positive control was required at commit {pc.group(2)}, the run's "
                   f"{git.group(1) if git else 'is not recorded'}")
    else:
        why += [f"env.txt's positive control: {x}" for x in G.pilot_commit_problems(pc.group(1), pc.group(2))]
    zg = data["man"].get("offsets_zeroed")
    if not re.search(r"^offsets_zeroed: yes ", env, re.M) or \
            f"crash gate and every check of the card in the run: bash bench/gpu_state.sh --expect-zeroed {zg}" \
            not in env:
        why.append("env.txt does not record the offsets zeroed and every check of the card as the zeroed one")
    b = data.get("builds")
    tree = b[ALT].get("tree") if b else None
    if not tree or not re.search(rf"^#33778 clone: \S+  HEAD [0-9a-f]{{40}}  tree {tree}  status: clean$", env, re.M):
        why.append("env.txt does not record the #33778 clone at the record's tree with no file modified")
        data["material"].append("the #33778 clone's tree is not recorded as the record's")
    rec = registered_record_sha()
    if not rec or not re.search(rf"^builds' record: {re.escape(HB.RECORD_REL)} sha256 {rec}; \d+ files of "
                                rf"{len(BUILDS)} builds, 0 differences$", env, re.M):
        why.append("env.txt does not record every file of both builds with its record's sha256")
        data["material"].append("the builds' files are not recorded as the record's")
    if not (run_dir / "gpu_state_after.txt").exists():
        why.append("the clock-state check at the end of the run is not recorded")
    for f in ("OFFSETS_NOT_RESTORED", "STOPPED.txt"):
        if (run_dir / f).exists():
            why.append(f"the run has {f}")
    for f in sorted(run_dir.glob("*/HANG.json")) + sorted(run_dir.glob("*/DRIVER_GONE.json")):
        why.append(f"{f.parent.name} has {f.name}")
    return why


def row_of(c: dict) -> str:
    e = c["est"]
    lvl = f"{100 * e['level']:.2f} %"
    ci = f"{G.ratio(e['lo'])} to {G.ratio(e['hi'])}" if e["m"] is not None else "-"
    word = c["verdict"] if c.get("judged") else f"not judged: {c.get('why')}"
    return (f"| {c['family']} | {c['arm']} | {len(e['docs'])} | {e.get('blocks', '-')} | {G.ratio(e['m'])} | "
            f"{ci} ({lvl}) | {D.fmt(e['df'], '.1f')} | {word} |")


def mean(xs):
    xs = [x for x in xs if x is not None]
    return st.mean(xs) if xs else None


def described(run_dir: Path, data: dict, tab: dict, out: set, comps: list[dict], failing: set, gated: bool) -> None:
    """Phase H's "Described, not judged"."""
    gd = Data(tab, out, data["order"])
    print("\n## Described, not judged")
    # acceptance by position, and the step cost (tokens a step over the rate ratio)
    per = {}
    for (rnd, arm, b), rec in data["records"].items():
        for (k, tag), p in GM.acceptance_by_position(rec).items():
            per[(rnd, arm, b, k, tag)] = p
    by = by_key(comps)
    for bd in BUILDS:
        for arm in MTP[bd]:
            got = [per.get((a["round"], arm, a["block"], a["instance"], a["tag"])) for a in tab.values()
                   if a["arm"] == arm]
            got = [x for x in got if x is not None]
            width = max((len(x) for x in got), default=0)
            cols = [mean(x[i] for x in got if len(x) > i) for i in range(width)]
            tps = [gd.tps(arm, a["block"], a["tag"]) for a in tab.values() if a["arm"] == arm and a["tag"] not in out]
            tps = [math.exp(x) for x in tps if x is not None]
            m = by[("positive", arm)]["est"]["m"]
            cost = st.mean(tps) / math.exp(m) if tps and m is not None else None
            print(f"- {arm}: acceptance by draft position "
                  + (", ".join(f"position {i + 1} {GM.fmt(c)}" for i, c in enumerate(cols)) if got
                     else "not read from any request's line") + f" over {len(got)} requests; tokens a step "
                  f"{GM.fmt(st.mean(tps) if tps else None)}, step cost (tokens a step over the rate ratio) "
                  f"{GM.fmt(cost)}")
    # the #33778 comparisons arm against arm, without the baselines
    for i, n in enumerate(DEPTHS):
        vals, gone = gd.d(MTP[ALT][i], MTP[STOCK][i])
        e = estimate(vals, EFFECT_LEVEL, gone, data["order"])
        print(f"- decode rate, {MTP[ALT][i]} against {MTP[STOCK][i]} (no baselines): {G.ratio(e['m'])} "
              f"({G.ratio(e['lo'])} to {G.ratio(e['hi'])}, 97.50 %)")
    # text identity, first differing character, length ratios
    for x, y in [(BASE[ALT], BASE[STOCK]), *zip(MTP[ALT], MTP[STOCK]),
                 *((a, BASE[b]) for b in BUILDS for a in MTP[b])]:
        same = tot = 0
        divs, lens = [], []
        for (a_, b, t), a in tab.items():
            if a_ != x or (y, b, t) not in tab:
                continue
            q = tab[(y, b, t)]["row"]
            tot += 1
            d = A.first_divergence(A.text(a["row"]), A.text(q))
            same += d == -1
            if d != -1:
                divs.append(d)
            lens.append(a["row"]["predicted_n"] / q["predicted_n"])
        print(f"- {x} against {y}: identical text in {same} of {tot} request pairs; median first differing "
              f"character {st.median(divs) if divs else '-'}; length ratio {GM.fmt(mean(lens))}")
    # every comparison by kind (means over the kind's per-request values)
    kinds = sorted({m["kind"] for m in data["meta"].values() if m.get("kind")})
    fns = [(c["family"], c["arm"], f) for c, f in zip(comps, comparison_values(gd))]
    print("- every comparison by kind (the mean of its per-request values over the kind's prompts):")
    for k in kinds:
        parts = []
        for fam, arm, vals in fns:
            v = [x for (p, _), x in vals.items() if data["meta"][p]["kind"] == k]
            parts.append(f"{fam} {arm} {G.ratio(st.mean(v)) if v else '-'}")
        print(f"  - {k}: " + "; ".join(parts))
    # two readings of the comparisons on fewer requests
    full = {a["tag"] for a in tab.values() if a["row"]["predicted_n"] != MAX_TOKENS}
    for name, (t2, o2) in {f"over only the prompts whose every request reached {MAX_TOKENS} tokens": (tab, out | full),
                           "without requests answered in a retry round":
                               ({k: a for k, a in tab.items() if a["round"] == "sq1"}, out)}.items():
        other = comparisons(Data(t2, o2, data["order"]))
        judge(other, failing, gated)
        res = G.compare(comps, other)
        changed = [(c, s) for c, s in res if s != "same"]
        print(f"- {name}: {len(t2)} requests, {len(o2)} prompts left out; "
              + ("; ".join(f"{c['family']} {c['arm']}: {s}" for c, s in changed) if changed
                 else ("every verdict the same" if res else "no verdicts to compare"))
              + "; " + "; ".join(f"{c['family']} {c['arm']} {G.ratio(c['est']['m'])}" for c in other))
    # clocks and power in decode windows
    samples = D.telemetry(run_dir)
    if not samples:
        print("- clocks and power: telemetry.csv is missing or unreadable")
    else:
        win = GM.windows(tab, data["records"])
        for arm in ARMS:
            dec = [s for key, (dw, _) in win.items() if tab[key]["arm"] == arm for s in GM.in_span(samples, *dw)]
            print(f"- {arm}, decode windows: SM {GM.fmt(mean(s['sm'] for s in dec), '.0f')} MHz, "
                  f"{GM.fmt(mean(s['w'] for s in dec), '.0f')} W, power cap in {sum(s['cap'] for s in dec)} of "
                  f"{len(dec)} samples")


def comparison_values(gd: Data) -> list[dict]:
    """Each comparison's per (prompt, block) values, in `comparisons`' order."""
    out = [gd.d(BASE[ALT], BASE[STOCK])[0]]
    out += [gd.d(arm, BASE[b])[0] for b in BUILDS for arm in MTP[b]]
    out += [gd.effect(n)[0] for n in DEPTHS]
    out += [gd.tokens(MTP[ALT][i], MTP[STOCK][i])[0] for i in range(len(DEPTHS))]
    out += [gd.d(MTP[b][0], MTP[b][1])[0] for b in BUILDS]
    return out


def reading(run_dir: Path, data: dict) -> int:
    attempts = data["attempts"]
    tab = table(attempts)
    out = left_out(tab)
    gd = Data(tab, out, data["order"])
    why = gates(run_dir, data)
    print(f"# Phase H, {run_dir.name}: {len(tab)} of {REPEATS * len(ARMS) * len(data['order'])} requests counted")
    for n in data["notes"]:
        print(f"- {n}")
    print("\n## Requests")
    for a in attempts:
        if a["answered"] and not a["ok"]:
            print(f"- not counted: {a['round']} {a['arm']} rep{a['block']} {a['tag']} attempt {a['attempt']}: "
                  f"{a['why']}")
    common = common_reason(attempts)
    if common:
        why.append(f"{common[1]} of {common[2]} first attempts answered do not count for one reason, "
                   f"'{common[0]}' (Phase D's \"Stopped runs\", per request)")
    missing = [(a, b, t) for b in range(REPEATS) for a in ARMS for t in data["order"] if (a, b, t) not in tab]
    print(f"- requests with no counted attempt after both retry rounds: {len(missing)}"
          + (f" ({', '.join(f'{a} rep{b} {t}' for a, b, t in missing[:40])}{' ...' if len(missing) > 40 else ''})"
             if missing else ""))
    print(f"- prompts left out for a counted request with fewer than {MIN_TOKENS} tokens or an end other than "
          f"length or stop: {sorted(out) or 'none'}")
    for a in sorted(tab.values(), key=lambda x: (x["arm"], x["block"], x["tag"])):
        r = a["row"]
        dn, da = r.get("draft_n") or 0, r.get("draft_n_accepted") or 0
        if D.is_mtp(a["arm"]) and (dn == 0 or da / dn < COLLAPSE):
            print(f"- acceptance below {COLLAPSE} (counted, reported): {a['arm']} rep{a['block']} {a['tag']} {da}/{dn}")

    rule = crash_rule(attempts)
    failing = {a for a, r in rule.items() if r["failing"]}
    print("\n## Crashes")
    crashes = [a for a in attempts if a["crash"] is not None]
    for a in crashes:
        c = a["crash"]
        cls = crash_counts_as(c, a["arm"])
        print(f"- {a['round']} {a['arm']} rep{a['block']} {a['tag']} attempt {a['attempt']} instance {a['instance']}: "
              f"class {cls or 'unreadable kernel log, left out of the baseline count'}"
              f"{'' if c.get('kernel_log_read') else ' (kernel log not read)'}, {c.get('error')}, at "
              f"{c.get('location')}, {a['tokens']} prompt tokens, Xid lines {c.get('xid_lines')}")
    print("\nBy arm and class (as counted):")
    for arm in ARMS:
        n = {k: sum(1 for a in crashes if a["arm"] == arm and crash_counts_as(a["crash"], arm) == k)
             for k in ("P", "D", "O", None)}
        if any(n.values()):
            print(f"- {arm}: P {n['P']}, D {n['D']}, O {n['O']}, unreadable (baseline) {n[None]}")
    print("\n### The crash rule (D and O crashes, weighted by the prompt tokens sent, each MTP arm against its own "
          "build's baseline)")
    for arm, r in rule.items():
        print(f"- {arm} against {r['against']}: {r['own']} own crashes against the baseline's {r['base']}; tokens "
              f"{r['tokens']:,} against {r['base_tokens']:,} (share {D.fmt(r['share'], '.4f')}); p "
              f"{D.fmt(r['p'], '.4f')}: {'FAILING' if r['failing'] else 'not failing'}"
              + (f"; {r['unreadable']} of its crashes had a kernel log that could not be read" if r["unreadable"] else "")
              + ("; this verdict rests only on crashes whose kernel log could not be read"
                 if r["rests_on_unreadable"] else ""))
    xids = data["xids"]
    print(f"\nEvery Xid line in kernel.log: {'kernel.log not read' if xids is None else len(xids)}")
    for _, _, _, line in xids or []:
        print(f"    {line}")

    gated = bool(why)
    comps = comparisons(gd)
    kn = judge(comps, failing, gated)
    if why:
        print("\nNo verdicts: " + "; ".join(why) + ".")
    print("\n## The families")
    print("| family | comparison | prompts | blocks | ratio | interval | df | verdict |")
    print("|---|---|---|---|---|---|---|---|")
    for c in comps:
        print(row_of(c))
    if not gated and kn != "holds":
        print(f"\nThe known negative {'fails' if kn == 'fails' else 'is not judged'}: the comparisons across builds "
              f"give no verdicts and the build is not switched; each build's comparisons within it are judged.")

    print("\n## Decision")
    dec = decision(comps, failing, gated, kn)
    if not dec["taken"]:
        print(f"- no decision ({dec['why']}): the stock build, and "
              + ("no speculation, since spec-mtpe-n1 fails the crash rule" if dec["setting"] == "no speculation"
                 else "Phase A's depth 1, stay"))
    else:
        for b in BUILDS:
            print(f"- Phase A's rule on the {b} build: {dec['settings'][b]}")
        print(f"- later phases: the {dec['build']} build, {dec['setting']}; the setting applies to one request at a "
              f"time, with thinking on, on prompts below 65,536 tokens")
    for line in dec["readme"]:
        print(f"- the README says: {line}")
    print("- measured with the card at stock clocks (both offsets at 0)")

    print("\n## Predictions")
    for name, res in predictions(comps, failing, gated, kn, data["material"]):
        print(f"- {name}: {res}")
    described(run_dir, data, tab, out, comps, failing, gated)
    return 1 if gated else 0


def main(argv: list[str]) -> int:
    if argv[:1] == ["--retries"]:
        if len(argv) != 3 or argv[1] not in ("1", "2"):
            print("usage: h_report.py --retries 1|2 RUN_DIR", file=sys.stderr)
            return 2
        try:
            for arm, b, tags in retries(Path(argv[2]), int(argv[1])):
                print(f"{arm} {b} {','.join(tags)}")
        except SystemExit as e:
            print(e, file=sys.stderr)
            return 1
        return 0
    if len(argv) != 1:
        print("usage: h_report.py RUN_DIR | --retries 1|2 RUN_DIR", file=sys.stderr)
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
