"""Phase N's report (PREREGISTRATION.md, Phase N, and its three dated addenda).

    python3 analysis/n_report.py results/n1_<stamp> > analysis/n_report_n1_<stamp>.md
        the report: the gates, the requests, the crashes and the crash rule, the
        families (the known negative, Q1, Q2 with each model's setting, Q3, Q4),
        the decision's README statements, the predictions scored, and what is
        described, not judged. It is a function of the run's directory alone (and
        of the committed files it names), so the same directory gives the same
        bytes. Exit 0: every gate passed and the grades were read; 1: a gate
        failed (no verdicts) or the grades, RUN_DIR/n_grade.json, are missing,
        empty or not the run's; 2: usage; 3: the report itself crashed (a
        traceback on standard error), which is never a result.
    python3 analysis/n_report.py --retries N results/n1_<stamp>
        the requests bench/run_d.sh sends again in retry round N (1 after the
        square, 2 after the first round): one line per arm-run, `ARM BLOCK
        TAG,TAG,...`, the arm-run's requests with no counted attempt so far, in
        the prompt file's order. An arm-run whose round-N directory exists has
        run that round and is not listed again.

Every level, threshold and rule is analysis/n_predictions.py's, imported: the
families' levels, the share of blocks a prompt needs (five of six), the prompts
a comparison may lose (ten), the known negative's pairs and share, `verdict`,
`eligible`, `choose`, `both`, `kn_pair`, `kn_holds`, `in_range` and `ended`. The
predictions' ranges are read from the registration's numbered list, each line
exactly once.

A request counts under Phase I's rules as its revision of 2026-12-12 states
them (analysis/i_report.py's `row_problem`: answered, at least 32 tokens, ended
by length or stop, its stream answered and within the rules, its final timings
its stream's) and Phase N's changes to them: its server names the build's
commit, has the build's libraries, ran the argv "Arms" registers for its arm,
and names its arm's file as the model it loads, with the architecture that
file's header gives (docs/weights/n_files.json); an MTP server creates its
draft context against its arm's file, and a baseline creates none; and its
server completed its warm-up request before it. A counted request of an MTP arm
whose row lacks the log's step counts is listed in the notes: the report's
described cost of a verification step is computed from them.

No verdict is computed, when the report is written, from a run whose manifest
differs from the registered one; `load` lists those problems, the prompt file's,
the build's and the model files' apart (`material`).
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import math
import re
import statistics as st
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "bench"))
import a_report as A  # noqa: E402
import d_report as D  # noqa: E402
import g_more as GM  # noqa: E402
import g_report as G  # noqa: E402
import h_report as H  # noqa: E402
import i_report as IR  # noqa: E402
import m_report as M  # noqa: E402
import n_builds as NB  # noqa: E402
import n_plan as PLAN  # noqa: E402
import n_predictions as NP  # noqa: E402

RUN = "n1"
SEED = NP.SEED
ARMS = tuple(NP.ARMS)
REPEATS = NP.BLOCKS
BUILD = NB.BUILD
ROUNDS = G.ROUNDS
MAX_TOKENS = NP.CAP
PROMPT_REL = H.PROMPT_REL
PROMPT_FILE = H.PROMPT_FILE
CLIENT_CPUS = IR.CLIENT_CPUS
REQUEST_BODY = IR.REQUEST_BODY
MODEL = {a: ("qwen36" if a.endswith(NP.SUFFIX36) else "qwen4") for a in ARMS}
BASE = {m: NP.arm(m, 0) for m in NP.MODELS}          # each model's own baseline


def section() -> str:
    """Phase N's section, its lines joined, as bench/run_d.sh joins them."""
    return PLAN.section((ROOT / NP.PREREG).read_text(encoding="utf-8"))


def once(pattern: str):
    got = re.findall(pattern, section())
    return got[0] if len(got) == 1 else None


def registered_prompt_sha() -> str | None:
    return once(r"`bench/prompts/h_prompts\.jsonl`, sha256 `([0-9a-f]{64})`")


def registered_limit() -> int | None:
    """The hang's limit as bench/run_d.sh reads it from Phase N's section."""
    reg = section()
    lines = re.findall(r"`BENCH_REQUEST_LIMITS=all:([0-9]+)`", reg)
    if reg.count("BENCH_REQUEST_LIMITS") != len(lines):
        return None
    if lines:
        return int(lines[-1])
    said = re.findall(r"A request unanswered within ([0-9]+) s while its server lives is a hang", reg)
    return int(said[0]) if len(said) == 1 else None


def registered_files() -> dict | None:
    """{model: (path, sha256, bytes)} for qwen36, qwen4 and qwen4-second, or None when the section
    does not give each exactly once."""
    try:
        return {m: (p, s, n) for m, p, s, n in PLAN.files()}
    except SystemExit:
        return None


def read_build() -> tuple[dict | None, str | None, str | None]:
    """(the build from its record, the record's registered sha256, why not)."""
    try:
        sha, _ = NB.registered((ROOT / NP.PREREG).read_text(encoding="utf-8"))
        return NB.read_record(sha), sha, None
    except NB.RecordError as e:
        return None, None, f"the build's record: {e}"


def expected(build: dict) -> dict:
    """What the runner records of the build when it is the record's, by build name as its manifest keeps it."""
    return {BUILD: {"commit": build["commit"], "server_sha256": build["files"]["llama-server"],
                    "lib_sha256": NB.expected_lib_hashes(build)}}


def arm_file(man: dict, arm: str):
    """The file an arm's server loads, as the manifest names it."""
    return man.get("alt_target2") if MODEL[arm] == "qwen36" else man.get("alt_target")


def arm_arch(arm: str) -> str:
    return NP.files()[MODEL[arm]]["architecture"]


# ---- one server, one request --------------------------------------------------------
def server_problem(srv: dict, arm: str, man: dict, want: dict | None, mapped0) -> str | None:
    """Why a server's answered requests do not count, or None: Phase H's checks of a counted
    request's server on this build (commit, libraries, mapped objects, the registered argv, the
    MTP parameters), and its arm's file named by its log as the model it loads, with the
    architecture that file's header gives, and, in an MTP arm, as the file its draft context is
    created against; a baseline creates none. And its server completed a warm-up request first:
    with draft-mtp at this commit a request's output depends on whether its server has served one
    (llama.cpp issue 34210)."""
    f = arm_file(man, arm)
    why = H.server_problem(srv, arm, dict(man, target=f), want, mapped0)
    if why:
        return why
    w = srv.get("warmup")
    if not (isinstance(w, dict) and w.get("ok") is True):
        return f"its server completed no warm-up request before it ({w!r})"
    ident = srv.get("server_identity") or {}
    if not M.same_path(ident.get("model_path"), f):
        return f"its server log names the model {ident.get('model_path')!r}, not its arm's file {f!r}"
    if ident.get("arch") != arm_arch(arm):
        return f"its server log names the architecture {ident.get('arch')!r}, not its file's {arm_arch(arm)!r}"
    draft = ident.get("mtp_draft_model")
    if D.is_mtp(arm):
        if not M.same_path(draft, f):
            return f"its log creates the MTP draft context against {draft!r}, not its arm's file {f!r}"
    elif draft:
        return f"a baseline whose log creates an MTP draft context, against {draft!r}"
    return None


def other_file(srv: dict, man: dict, arm: str) -> str | None:
    """What a server's log names other than its arm's file, the model it loads or its MTP draft
    context, answered or not; None when it names nothing else."""
    ident = srv.get("server_identity") or {}
    f = arm_file(man, arm)
    for what, got in (("the model", ident.get("model_path")), ("its MTP draft context", ident.get("mtp_draft_model"))):
        if got and not M.same_path(got, f):
            return f"{what} {got!r}"
    return None


STEP_COUNTS = ("log_draft_calls", "log_accept_calls", "log_gen_drafts", "log_drafted", "log_accepted")


def step_counts_missing(row: dict, arm: str) -> list[str]:
    """The log's per-request step counts an MTP arm's row lacks (the draft calls, the accept calls, the
    drafts, the tokens drafted and accepted: the server's statistics line after the request minus the
    one before); a baseline's row has none to keep."""
    if not D.is_mtp(arm):
        return []
    return [k for k in STEP_COUNTS if not (isinstance(row.get(k), int) and not isinstance(row.get(k), bool))]


def row_problem(row: dict, arm: str, meta: dict) -> str | None:
    """Why an answered request does not count, its server aside: Phase I's rules for a streamed arm."""
    return IR.row_problem(row, arm, meta)


# ---- the run -------------------------------------------------------------------------
def manifest_problems(man: dict, where: str, order: list[str], arms: list[str], limit: int | None,
                      square: bool, block: int | None = None) -> list[str]:
    """Every field of a manifest that differs from the registered run, the prompt file, the build and
    the model files aside."""
    want = {k: v for k, v in A.MANIFEST.items() if k not in ("prompt_set_sha256", "n_prompts", "prompt_set")}
    sb = man.get("server_bin") if isinstance(man.get("server_bin"), dict) else {}
    want.update({"prompt_set": "h100", "ctx": str(D.CTX), "common_args": list(A.COMMON), "hardcap_suffix": None,
                 "arms": {a: D.flags_of(a) for a in arms}, "arm_concurrency": {a: 1 for a in arms},
                 "arm_ctx": {a: str(D.CTX) for a in arms}, "load_pilot": False, "port": D.PORT, "kv": "q8_0",
                 "resume": True, "graph_debug": False, "pilot_set": None, "registered_tags": order,
                 "prompt_file": PROMPT_REL, "bin_suffix": NB.SUFFIX, "arm_build": {a: BUILD for a in arms},
                 "arm_server_bin": {a: sb.get(BUILD) for a in arms},
                 "request_limits": {"all": limit} if limit is not None else "a registered limit",
                 "max_tokens": MAX_TOKENS, "stream": True, "nostream_suffix": D.NOSTREAM_SUFFIX,
                 "arm_streamed": {a: True for a in arms}, "request_body": REQUEST_BODY,
                 "client_cpus": CLIENT_CPUS, "model_suffix": NP.SUFFIX4, "model2_suffix": NP.SUFFIX36,
                 "n_build": True, "model2_drop": list(NP.Q4_FLAG), "d2t_log": NP.D2T_LOG,
                 "arm_target": {a: arm_file(man, a) for a in arms}, "arm_arch": {a: arm_arch(a) for a in arms}})
    if square:
        want.update({"schedule_seed": SEED, "order_mode": "williams", "repeats": REPEATS, "only_tags": None,
                     "block": None, "n_prompts": len(order), "schedule": [list(r) for r in NP.schedule()]})
    else:
        want.update({"order_mode": "cyclic", "repeats": 1, "block": block})
    out = [f"{where} manifest {k} is {man.get(k)!r}, the registration {v!r}" for k, v in want.items()
           if man.get(k) != v]
    if set(sb) != {BUILD}:
        out.append(f"{where} manifest server_bin is {man.get('server_bin')!r}, not the one binary of {BUILD}")
    if not square and not (man.get("only_tags") and all(t in order for t in man["only_tags"])):
        out.append(f"{where} manifest only_tags is {man.get('only_tags')!r}, not tags of the registered list")
    gate = man.get("crash_gate")
    if not (isinstance(gate, list) and gate[:3] == ["bash", "bench/gpu_state.sh", "--expect-zeroed"]
            and len(gate) == 4 and gate[3] == man.get("offsets_zeroed")):
        out.append(f"{where} crash gate is {gate!r}, not the zeroed check against the clocks recorded at the zeroing")
    return out


def material_problems(man: dict, where: str, want: dict | None, tree: str | None, reg_prompt: str | None,
                      reg_record: str | None) -> list[str]:
    """Where a manifest's prompt file or build is not the registered one."""
    out = []
    if man.get("prompt_file_sha256") != reg_prompt:
        out.append(f"{where} ran the prompt file of sha256 {man.get('prompt_file_sha256')!r}, the registration "
                   f"{reg_prompt!r}")
    if man.get("build_record") != {"path": NB.RECORD_REL, "sha256": reg_record}:
        out.append(f"{where} read the build's record {man.get('build_record')!r}, not the registered one")
    if want is None:
        return out
    if man.get("build_expect") != want:
        out.append(f"{where} held its servers to another build than the record's")
    if man.get("build_tree") != tree:
        out.append(f"{where} names the build's tree {man.get('build_tree')!r}, not the record's")
    if man.get("server_sha256") != {BUILD: want[BUILD]["server_sha256"]}:
        out.append(f"{where} hashed llama-server as {man.get('server_sha256')!r}, not the record's")
    if man.get("server_lib_sha256") != {BUILD: want[BUILD]["lib_sha256"]}:
        out.append(f"{where} hashed other libraries than the record's when it started")
    return out


def model_problems(man: dict, where: str) -> list[str]:
    """Where a manifest's model files are not the registered ones: Qwen4's file, as MODEL_TARGET and as
    the `-mtp1207` arms' file, with its second file, and Qwen3.6's, each of the sha256 the section gives."""
    reg = registered_files()
    if reg is None:
        return ["Phase N's section gives a model file's path, sha256 and size other than once"]
    out = []
    for key in ("target", "alt_target"):
        if Path(man.get(key) or "").parts[-2:] != Path(reg["qwen4"][0]).parts[-2:]:
            out.append(f"{where} {key} is {man.get(key)!r}, not the registered {reg['qwen4'][0]}")
    if Path(man.get("alt_target2") or "").parts[-2:] != Path(reg["qwen36"][0]).parts[-2:]:
        out.append(f"{where} alt_target2 is {man.get('alt_target2')!r}, not the registered {reg['qwen36'][0]}")
    want4 = {Path(reg[m][0]).name: reg[m][1] for m in ("qwen4", "qwen4-second")}
    for key in ("target_files", "alt_target_files"):
        got = {Path(x.get("path") or "").name: x.get("sha256") for x in man.get(key) or []}
        if got != want4:
            out.append(f"{where} {key} hash to {got}, the registration {want4}")
    got = {Path(x.get("path") or "").name: x.get("sha256") for x in man.get("alt_target2_files") or []}
    if got != {Path(reg["qwen36"][0]).name: reg["qwen36"][1]}:
        out.append(f"{where} alt_target2_files hash to {got}, not the registered {reg['qwen36'][1]}")
    return out


def runner_sha256() -> str:
    """bench/retest_runner.py's sha256 in this tree, which a run's manifest records as the runner that ran."""
    return hashlib.sha256((ROOT / "bench" / "retest_runner.py").read_bytes()).hexdigest()


def load(run_dir: Path) -> dict:
    """Every attempt of every request, each marked counted or not, with the run's problems;
    SystemExit when the square's manifest cannot be read."""
    run_dir = Path(run_dir)
    problems, material, notes = [], [], []
    man = D.read_json(run_dir / "sq1" / "manifest.json")
    if not isinstance(man, dict):
        raise SystemExit(f"{run_dir}/sq1/manifest.json is missing or not JSON")
    order, meta = H.prompt_meta()
    reg_prompt = registered_prompt_sha()
    if reg_prompt is None:
        material.append("Phase N's section gives the prompt file's sha256 other than once")
    if hashlib.sha256(PROMPT_FILE.read_bytes()).hexdigest() != reg_prompt:
        material.append(f"{PROMPT_REL} in this tree is not the registered file")
    build, reg_record, why = read_build()
    want = expected(build) if build is not None else None
    tree = build["tree"] if build is not None else None
    if build is None:
        material.append(why)
    limit = registered_limit()
    if limit is None:
        problems.append("Phase N's section gives no single request limit")
    problems += manifest_problems(man, "sq1", order, list(ARMS), limit, square=True)
    material += material_problems(man, "sq1", want, tree, reg_prompt, reg_record)
    material += model_problems(man, "sq1")
    if man.get("runner_sha256") != runner_sha256():
        notes.append("the runner that ran is not byte-identical to bench/retest_runner.py in this tree")
    records = {}
    keys = ("target_sha256", "target_files", "alt_target", "alt_target_files", "alt_target2", "alt_target2_files")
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
                    material += model_problems(rman, f.parent.name)
                    if [rman.get(x) for x in keys] != [man.get(x) for x in keys]:
                        problems.append(f"{f.parent.name} hashed other model files than sq1 did")
                    if rman.get("offsets_zeroed") != man.get("offsets_zeroed"):
                        problems.append(f"{f.parent.name} ran against other zeroed clocks than sq1")
                if isinstance(res, dict):
                    if not isinstance(res.get("crashed"), list):
                        problems.append(f"{f.parent.name}/{f.name}: its crashes are not a list, as BENCH_RESUME=on "
                                        f"writes them")
                        res["crashed"] = []
                    if rnd != "sq1" and res.get("block") != b:
                        problems.append(f"{f.parent.name}/{f.name} records block {res.get('block')!r}, not {b}")
                    # a square's record holds its block in "repeat", which analysis/n_grade.py keys its grades on
                    if rnd == "sq1" and res.get("repeat") != b:
                        problems.append(f"{f.parent.name}/{f.name} records repeat {res.get('repeat')!r}, not {b}")
                    res["_dir"] = str(f.parent)
                    records[(rnd, arm, b)] = res
                elif rnd == "sq1" or f.parent.exists():
                    notes.append(f"{f.parent.name}/{f.name} is missing or not JSON")
    # the run's first server's mapped objects, the reference for every server: one build
    first = [(b, a) for b, row in enumerate(man.get("schedule") or []) for a in row]
    mapped0 = next((D.mapped_sig(s) for b, a in first for s in (records.get(("sq1", a, b)) or {}).get("servers") or []
                    if "error" not in D.mapped_sig(s)), None)
    if mapped0 is None:
        problems.append(f"no {BUILD} server records what it mapped, so the libraries in use are unchecked")
    attempts = []
    for (rnd, arm, b), res in records.items():
        servers = {s.get("instance"): s for s in res.get("servers") or []}
        why_srv = {k: server_problem(s, arm, man, want, mapped0) for k, s in servers.items()}
        for k, s in servers.items():
            other = other_file(s, man, arm)
            if other:
                material.append(f"{rnd} {arm} rep{b} instance {k}: its server log names {other}, not its arm's file")
        for r in res.get("rows") or []:
            k = r.get("server_instance")
            why = (f"no record of its server instance {k}" if k not in servers else why_srv[k]) \
                or row_problem(r, arm, meta)
            lacks = step_counts_missing(r, arm)
            if lacks and why is None:
                notes.append(f"{rnd} {arm} rep{b} {r.get('tag')}: a counted request without the log's step counts "
                             f"{lacks}")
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
    H.attempt_tokens(attempts, notes)
    IR.fill_rows(attempts, notes)
    IR.sent_once(attempts, notes)
    return {"man": man, "order": order, "meta": meta, "problems": problems + material, "material": material,
            "notes": notes, "attempts": attempts, "records": records, "build": build,
            "xids": D.kernel_xids(run_dir)}


def table(attempts: list[dict], rounds=ROUNDS) -> dict:
    """(arm, block, tag) -> the counted answered attempt, the first in round order."""
    return G.table(attempts, rounds)


def left_out(tab: dict) -> set:
    return H.left_out(tab)


def common_reason(attempts: list[dict]):
    """g_report's rule, either model's baseline a baseline."""
    return G.common_reason([dict(a, arm=G.BASE) if a["arm"] in BASE.values() else a for a in attempts])


def retries(run_dir: Path, n: int) -> list[tuple[str, int, list[str]]]:
    """(arm, block, tags) for retry round n: each arm-run's requests with no counted attempt in the
    rounds before it, in the prompt file's order."""
    run_dir = Path(run_dir)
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


# ---- the report: the rules -----------------------------------------------------------
IS = IR.IS
MIN_BLOCKS = NP.min_blocks(REPEATS)                  # five of six, every request a comparison uses counted
MAX_OUT = NP.MAX_OUT                                 # prompts a judged comparison may lose
DEPTH = {NP.arm(m, d): d for m in NP.MODELS for d in (0, *NP.DEPTHS)}
MTP_ARMS = tuple(a for a in ARMS if DEPTH[a])
GRADES = "n_grade.json"
CRASHED = 3                                          # the exit status of a report that crashed
SHOWN = "depth 2 more than 2 % slower"
NOT_SHOWN = "not shown more than 2 % slower"
GAIN_WORDS = {"faster": "larger", "slower": "smaller", "not shown": "not shown"}


class Data:
    """The counted requests of a reading: rows by (arm, block, tag) and the prompts left out."""

    def __init__(self, tab: dict, out: set, order: list[str]):
        self.tab, self.out, self.order = tab, set(out), list(order)

    def row(self, arm, b, p):
        a = self.tab.get((arm, b, p))
        return a["row"] if a else None

    def lr(self, arm, b, p):
        r = self.row(arm, b, p)
        return D.rate(r) if r else None

    def build(self, fn, units=None) -> tuple[dict, list[str]]:
        vals, gone = {}, []
        for p in (self.order if units is None else units):
            if p in self.out:
                gone.append(p)
                continue
            for b in range(REPEATS):
                v = fn(p, b)
                if v is not None:
                    vals[(p, b)] = v
        return vals, gone

    def d(self, arm, ref, units=None):
        """arm against ref, the log ratio of the whole responses' rates, per (prompt, block)."""
        def f(p, b):
            x, y = self.lr(arm, b, p), self.lr(ref, b, p)
            return x - y if x is not None and y is not None else None
        return self.build(f, units)

    def gains(self, a4, b4, a36, b36):
        """Q4: Qwen4's log gain less Qwen3.6's, per (prompt, block) in which all four requests counted."""
        def f(p, b):
            v = [self.lr(x, b, p) for x in (a4, b4, a36, b36)]
            return (v[0] - v[1]) - (v[2] - v[3]) if None not in v else None
        return self.build(f)

    def first_k(self, arm, ref):
        """arm against ref over the first k tokens of both responses, k the fewer either generated, each read up
        to the end of the first step that reaches k (bench/i_stream.py's `window_end`). k is taken per (prompt,
        block), the two requests of one block; when the known negative holds each arm's response has the same
        length in every block, and k is the registration's, one per prompt."""
        def at(r, k):
            s = (r.get("stream") or {}).get("steps")
            x = IS.window_end(s, k, r.get("predicted_n")) if isinstance(s, list) else None
            return math.log(x["rate"]) if x and x["placed"] and x["rate"] else None

        def f(p, b):
            x, y = self.row(arm, b, p), self.row(ref, b, p)
            if not x or not y:
                return None
            k = min(x["predicted_n"], y["predicted_n"])
            u, v = at(x, k), at(y, k)
            return u - v if u is not None and v is not None else None
        return self.build(f)


def estimate(vals: dict, gone, level: float, units, max_out: int = MAX_OUT) -> dict:
    """Phase H's estimator (analysis/g_report.py's): a prompt kept needs MIN_BLOCKS blocks; judged with at most
    `max_out` of the units left out or short."""
    units = tuple(units)
    return G.estimate(vals, level, gone, min_blocks=MIN_BLOCKS, min_docs=len(units) - max_out, units=units)


def ratio(x) -> str:
    return G.ratio(x)


def two_sided(e: dict) -> str:
    """faster, slower or not shown, from a two-sided interval on a log ratio (n_predictions' `verdict`)."""
    return NP.verdict(math.exp(e["lo"]), math.exp(e["hi"]))


def choice_word(e: dict) -> str:
    return SHOWN if math.exp(e["hi"]) < NP.NEAR else NOT_SHOWN


def gain_word(e: dict) -> str:
    return GAIN_WORDS[two_sided(e)]


# ---- the known negative --------------------------------------------------------------
def known_negative(tab: dict, order: list[str]) -> dict:
    """Within each arm, each prompt's text, reasoning and answer, across the blocks where its request counted:
    n_predictions' `kn_pair` for each pair of arm and prompt, `kn_holds` over the six arms."""
    states, differing = {}, []
    for arm in ARMS:
        s = []
        for t in order:
            texts = [NP.text(tab[(arm, b, t)]["row"]) for b in range(REPEATS) if (arm, b, t) in tab]
            x = NP.kn_pair(texts, REPEATS)
            s.append(x)
            if x == "differs":
                differing.append((arm, t))
        states[arm] = s
    holds = NP.kn_holds(states)
    judged = sum(x != "not judged" for s in states.values() for x in s)
    return {"states": states, "holds": holds, "differing": differing, "judged": judged,
            "not_judged": {a: s.count("not judged") for a, s in states.items()},
            "state": "not judged" if holds is None else ("holds" if holds else "fails")}


# ---- crashes -------------------------------------------------------------------------
def crash_counts_as(c: dict, arm: str) -> str | None:
    return G.crash_counts_as(c, G.BASE if DEPTH.get(arm) == 0 else arm)


def crash_rule(attempts: list[dict]) -> dict:
    """Per MTP arm: g_report's crash rule against its own model's baseline, under g_report's names."""
    out = {}
    for arm in MTP_ARMS:
        base = BASE[MODEL[arm]]
        names = {base: G.BASE, arm: G.MTP[1]}
        mine = [dict(x, arm=names[x["arm"]]) for x in attempts if x["arm"] in names]
        out[arm] = {**G.crash_rule(mine)[G.MTP[1]], "against": base}
    return out


# ---- the families --------------------------------------------------------------------
def families(gd: Data, failing: set, gated: bool, kn: str) -> dict:
    """Q1 to Q4 estimated and judged, each model's setting by `choose`, and the reading of Q1 and Q3 together.
    A comparison has no verdict when the run is gated, when an arm it uses fails the crash rule, when the known
    negative does not hold, or when too few prompts are kept; in that order."""
    o = gd.order
    comps: list[dict] = []

    def why_not(arms, e, force=None):
        if gated:
            return "no verdicts in this run"
        bad = [a for a in arms if a in failing]
        if bad:
            return f"{', '.join(bad)} failing the crash rule"
        if kn != "holds":
            return f"the known negative {'fails' if kn == 'fails' else 'is not judged'}: no verdict but its own"
        if force:
            return force
        if not e["judged"]:
            return (f"{len(e['docs'])} prompts kept ({len(e['gone'])} left out, {len(e['short'])} short of "
                    f"{MIN_BLOCKS} blocks with every request it uses counted)")
        return None

    def add(key, label, arms, vg, level, word, force=None):
        vals, gone = vg
        e = estimate(vals, gone, level, o)
        why = why_not(arms, e, force)
        c = {"key": key, "label": label, "arms": tuple(arms), "est": e, "level": level, "why": why,
             "judged": why is None, "verdict": word(e) if why is None else None, "vals": vals}
        comps.append(c)
        return c

    b4, b36 = BASE["qwen4"], BASE["qwen36"]
    q1 = add("q1", f"Q1: {b4} against {b36}", (b4, b36), gd.d(b4, b36), NP.Q1_LEVEL, two_sided)
    q2, ch = {}, {}
    for m in NP.MODELS:
        for d in NP.DEPTHS:
            a = NP.arm(m, d)
            q2[(m, d)] = add(("q2", m, d), f"Q2: {a} against {BASE[m]}", (a, BASE[m]), gd.d(a, BASE[m]),
                             NP.Q2_LEVEL, two_sided)
    for m in NP.MODELS:
        a2, a3 = NP.arm(m, 2), NP.arm(m, 3)
        ch[m] = add(("choice", m), f"the choice: {a2} against {a3}", (a2, a3), gd.d(a2, a3), NP.CHOICE_TWO_SIDED,
                    choice_word)
    setting, elig = {}, {}
    for m in NP.MODELS:
        elig[m] = {d: bool(q2[(m, d)]["judged"] and NP.eligible(math.exp(q2[(m, d)]["est"]["lo"])))
                   for d in NP.DEPTHS}
        if gated or kn != "holds":
            setting[m] = None
            continue
        est = {d: math.exp(q2[(m, d)]["est"]["m"]) for d in NP.DEPTHS if q2[(m, d)]["judged"]}
        up = math.exp(ch[m]["est"]["hi"]) if ch[m]["judged"] else None
        setting[m] = NP.choose(est, elig[m], up)
    s4, s36 = setting["qwen4"] or 0, setting["qwen36"] or 0
    a4, a36 = NP.arm("qwen4", s4), NP.arm("qwen36", s36)
    q3 = add("q3", f"Q3: {a4} against {a36}", (a4, a36), gd.d(a4, a36), NP.Q3_LEVEL, two_sided)
    force = None if (s4 and s36) else "a setting is no speculation"
    q4 = add("q4", f"Q4: {a4} over {b4} against {a36} over {b36}", (a4, b4, a36, b36),
             gd.gains(a4, b4, a36, b36) if not force else ({}, []), NP.Q4_LEVEL, gain_word, force)
    both = NP.both(q1["verdict"], q3["verdict"]) if q1["judged"] and q3["judged"] else None
    return {"comps": comps, "q1": q1, "q2": q2, "choice": ch, "setting": setting, "eligible": elig, "q3": q3,
            "q4": q4, "both": both}


def setting_name(d) -> str:
    return "not chosen" if d is None else ("no speculation" if d == 0 else f"MTP at depth {d}")


# ---- the predictions -----------------------------------------------------------------
PREDICTION_LINES = {
    "kn": r"1\. The known negative holds: no arm's text for a prompt differs between blocks beyond the share "
          r"allowed\.",
    "q4": r"2\. Q2, Qwen4: depths 2 and 3 are each more than 1 % faster than no speculation, depth 2 rounds to "
          r"(\d\.\d\d) to (\d\.\d\d) and depth 3 to (\d\.\d\d) to (\d\.\d\d)\.",
    "setting": r"3\. Qwen4's setting is not predicted: depth 2 over depth 3 rounds to (\d\.\d\d) to (\d\.\d\d)\.",
    "q36": r"4\. Q2, Qwen3\.6: depth 2 is more than 1 % faster than no speculation, rounding to (\d\.\d\d) to "
           r"(\d\.\d\d)\.",
    "gain": r"5\. Q4, if both settings are depth 2: Qwen4's gain over Qwen3\.6's rounds to (\d\.\d\d) to "
            r"(\d\.\d\d); its direction is not predicted\.",
    "none": r"6\. Q1 and Q3: no direction is predicted, nor Qwen3\.6's gain at depth 3 or its setting\.",
}


def registered_predictions() -> dict | None:
    """{name: the numbers its line gives}, each line of the registration's list found exactly once, else None."""
    sec = section()
    out = {}
    for k, pat in PREDICTION_LINES.items():
        got = re.findall(pat, sec)
        if len(got) != 1:
            return None
        g = got[0]
        if re.compile(pat).groups == 0:
            out[k] = ()
        else:
            out[k] = tuple(float(x) for x in (g if isinstance(g, tuple) else (g,)))
    return out


def range_score(c: dict, lo: float, hi: float) -> str:
    x = math.exp(c["est"]["m"])
    ok = NP.in_range(x, lo, hi)
    return (f"{x:.4f} rounds to {D.round2(x)}, {'within' if ok else 'outside'} {lo:.2f} to {hi:.2f}: "
            f"{'correct' if ok else 'wrong'}")


def predictions(fam: dict, kn: dict, gated: bool, material: list[str] | None = None) -> list[tuple[str, str]]:
    """Each registered prediction scored as the section says: prediction 1 on the counts, whatever the families
    give, in a run without verdicts too when its prompt file, build and model files are the registered ones (as
    earlier phases score it); any other not scored when a comparison it uses is not judged or gives no verdict,
    a range on the point estimate rounded to two decimals, a direction on the verdict."""
    reg = registered_predictions()
    if reg is None:
        return [("the predictions", "not scored: the registration's numbered list does not read, each line once")]
    out = []
    if gated and material:
        out.append(("1, the known negative holds", f"not scored: {material[0]}"))
    elif kn["holds"] is None:
        out.append(("1, the known negative holds", "not scored: the known negative is not judged"))
    else:
        out.append(("1, the known negative holds",
                    f"{'correct' if kn['holds'] else 'wrong'}: {len(kn['differing'])} of {kn['judged']} judged pairs "
                    f"of arm and prompt differ, at most {NP.KN_SHARE * kn['judged']:.2f} allowed"))
    if gated:
        out.append(("2 to 6", "not scored: no verdicts in this run"))
        return out

    def depth(m, d, lo, hi):
        c = fam["q2"][(m, d)]
        if not c["judged"]:
            return f"depth {d} not scored ({c['why']})"
        e = fam["eligible"][m][d]
        return (f"depth {d} more than 1 % faster: {'correct' if e else 'wrong'} (lower end "
                f"{ratio(c['est']['lo'])}); {range_score(c, lo, hi)}")
    r = reg["q4"]
    out.append(("2, Q2, Qwen4", "; ".join((depth("qwen4", 2, r[0], r[1]), depth("qwen4", 3, r[2], r[3])))))
    c = fam["choice"]["qwen4"]
    out.append(("3, Qwen4's depth 2 over depth 3",
                range_score(c, *reg["setting"]) if c["judged"] else f"not scored ({c['why']})"))
    out.append(("4, Q2, Qwen3.6", depth("qwen36", 2, *reg["q36"])))
    s = fam["setting"]
    c = fam["q4"]
    if s["qwen4"] != 2 or s["qwen36"] != 2:
        res = (f"not scored: the settings are not both depth 2 (Qwen4 {setting_name(s['qwen4'])}, Qwen3.6 "
               f"{setting_name(s['qwen36'])})")
    elif not c["judged"]:
        res = f"not scored ({c['why']})"
    else:
        res = range_score(c, *reg["gain"])
    out.append(("5, Q4 with both settings at depth 2", res))
    out.append(("6, Q1 and Q3", "nothing to score: no direction is predicted"))
    return out


# ---- the gates -----------------------------------------------------------------------
def gates(run_dir: Path, data: dict) -> list[str]:
    """Every registered reason not to compute verdicts ("Rules", the paragraph after the list)."""
    why = list(data["problems"])
    if not (run_dir / "RUN_COMPLETE").exists():
        why.append("the driver did not write RUN_COMPLETE")
    env = D.read_text(run_dir / "env.txt") or ""
    if not re.search(r"^pilot: 0 ", env, re.M) or "pilot" in run_dir.resolve().parts:
        why.append("env.txt does not record a run that is not a pilot")
    m = re.search(r"^run: (\S+) ", env, re.M)
    if not m or m.group(1) != RUN:
        why.append(f"env.txt names run {m.group(1) if m else None!r}, not {RUN}")
    pc = re.search(r"^positive control: pass \S*/nload_\d{8}_\d{6} pilot commit ([0-9a-f]{40}) run commit "
                   r"([0-9a-f]{40})$", env, re.M)
    git = re.search(r"^git: ([0-9a-f]{40}) ", env, re.M)
    if not re.search(r"^git: [0-9a-f]{40} 0 modified tracked files$", env, re.M):
        why.append("env.txt does not record the run's commit with no tracked file modified")
    if not pc:
        why.append("env.txt records no passing control from a Phase N load pilot")
    elif not (git and git.group(1) == pc.group(2)):
        why.append(f"env.txt's control was required at commit {pc.group(2)}, the run's "
                   f"{git.group(1) if git else 'is not recorded'}")
    else:
        why += [f"env.txt's control: {x}" for x in G.pilot_commit_problems(pc.group(1), pc.group(2))]
    zg = data["man"].get("offsets_zeroed")
    if not re.search(r"^offsets_zeroed: yes ", env, re.M) or \
            f"crash gate and every check of the card in the run: bash bench/gpu_state.sh --expect-zeroed {zg}" \
            not in env:
        why.append("env.txt does not record the offsets zeroed and every check of the card as the zeroed one")
    b = data.get("build")
    if not b or not re.search(rf"^build's clone: \S+  HEAD {b['commit']}  tree {b['tree']}  status: clean$", env, re.M):
        why.append("env.txt does not record the build's clone at the record's commit and tree with no file modified")
        data["material"].append("env.txt does not record the build's clone at the record's commit and tree with no file modified")
    _, rec, _ = read_build()
    if not rec or not re.search(rf"^build's record: {re.escape(NB.RECORD_REL)} sha256 {rec}; \d+ files of 1 build, "
                                rf"0 differences$", env, re.M):
        why.append("env.txt does not record every file of the build with its record's sha256")
        data["material"].append("env.txt does not record every file of the build with its record's sha256")
    reg = registered_files()
    lines = {"qwen4": "new model file", "qwen36": "Qwen3.6's file", "qwen4-second": "its second file"}
    if reg is None or any(not re.search(rf"^{re.escape(lines[k])}: {re.escape(reg[k][0])} sha256 {reg[k][1]} "
                                        rf"\({reg[k][2]} bytes\)$", env, re.M) for k in lines) \
            or not re.search(r"^model check: checked: 3 files, 3 distinct", env, re.M):
        why.append("env.txt does not record the three model files hashed against their registered sha256")
        data["material"].append("env.txt does not record the three model files hashed against their registered sha256")
    if not (run_dir / "gpu_state_after.txt").exists():
        why.append("the clock-state check at the end of the run is not recorded")
    for f in ("OFFSETS_NOT_RESTORED", "STOPPED.txt"):
        if (run_dir / f).exists():
            why.append(f"the run has {f}")
    for name in ("HANG.json", "DRIVER_GONE.json", "NO_WARMUP.json", "LOAD_STOPPED.json"):
        for f in sorted(run_dir.glob(f"*/{name}")):
            why.append(f"{f.parent.name} has {f.name}")
    common = common_reason(data["attempts"])
    if common:  # one reason across the square: the run's, not a request's
        why.append(f"{common[1]} of {common[2]} first attempts answered do not count for one reason, "
                   f"'{common[0]}' (Phase D's \"Stopped runs\", per request)")
    return why


# ---- the grades ----------------------------------------------------------------------
def read_grades(run_dir: Path, name: str = GRADES,
                writer: str = "analysis/n_grade.py") -> tuple[dict | None, str | None]:
    """RUN_DIR/n_grade.json, analysis/n_grade.py's output, or why it is refused: missing, empty, not JSON, not a
    list of grades, another run's, or grading nothing."""
    f = run_dir / name
    if not f.is_file():
        return None, f"{name} is missing: {writer} writes it after the run"
    raw = f.read_text(encoding="utf-8", errors="replace")
    if not raw.strip():
        return None, f"{name} is empty"
    try:
        g = json.loads(raw)
    except ValueError as e:
        return None, f"{name} is not JSON ({e})"
    if not isinstance(g, dict) or not isinstance(g.get("graded"), list):
        return None, f"{name} holds no list of grades"
    if g.get("run") != run_dir.name:
        return None, f"{name} grades run {g.get('run')!r}, not {run_dir.name}"
    if not g["graded"]:
        return None, f"{name} grades no response"
    bad = [x for x in g["graded"] if not complete(x)]
    if bad:
        return None, (f"{name} holds {len(bad)} grades without a whole key (dir, arm, block, tag and attempt, "
                      f"the block a number), the first {json.dumps({k: bad[0].get(k) for k in KEY} if isinstance(bad[0], dict) else bad[0])}")
    return g, None


KEY = ("dir", "arm", "block", "tag", "attempt")
GRADED_KINDS = ("math", "code")          # the prompt list's kinds the grader grades: GSM8K and HumanEval


def is_int(x) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def complete(x) -> bool:
    return (isinstance(x, dict) and all(isinstance(x.get(k), str) and x[k] for k in ("dir", "arm", "tag"))
            and is_int(x.get("block")) and is_int(x.get("attempt")))


def content_sha256(row: dict) -> str:
    return hashlib.sha256((row.get("content") or "").encode("utf-8")).hexdigest()


def grades_problem(g: dict, tab: dict, meta: dict, name: str = GRADES) -> str | None:
    """Why grades read whole are still not this run's: a counted request of a graded prompt without its grade,
    or a grade whose content_sha256 is not its counted request's answer text."""
    cg = counted_grades(g, tab)
    need = [k for k in sorted(tab) if (meta.get(k[2]) or {}).get("kind") in GRADED_KINDS]
    missing = [k for k in need if k not in cg]
    if missing:
        a, b, t = missing[0]
        return f"{name} grades {len(need) - len(missing)} of the {len(need)} counted graded requests, not {a} rep{b} {t}"
    other = [k for k in need if cg.get(k, {}).get("content_sha256") != content_sha256(tab[k]["row"])]
    if other:
        a, b, t = other[0]
        return (f"{name}: {len(other)} grades are of another answer text than their counted request's, the first "
                f"{a} rep{b} {t}")
    return None


def round_of(d: str) -> str | None:
    """The retry round of a record's directory: sq1, retry_<arm>_rep<b> or retry2_<arm>_rep<b>."""
    if d == "sq1":
        return "sq1"
    for rnd in ROUNDS[1:][::-1]:
        if d.startswith(f"{rnd}_"):
            return rnd
    return None


def counted_grades(g: dict, tab: dict) -> dict:
    """{(arm, block, tag): grade} for each counted request the grades hold, matched by round, arm, block, tag and
    attempt."""
    want = {(a["round"], a["arm"], a["block"], a["tag"], a["attempt"]): k for k, a in tab.items()}
    out = {}
    for x in g["graded"]:
        if not isinstance(x, dict):
            continue
        k = want.get((round_of(str(x.get("dir"))), x.get("arm"), x.get("block"), x.get("tag"), x.get("attempt")))
        if k is not None:
            out[k] = x
    return out


# ---- described -----------------------------------------------------------------------
def mean(xs):
    xs = [x for x in xs if x is not None]
    return st.mean(xs) if xs else None


def median(xs):
    xs = [x for x in xs if x is not None]
    return st.median(xs) if xs else None


def pooled(gd: Data, arms: tuple, keys) -> float | None:
    """Each arm's tokens over its decode time summed over the comparison's (prompt, block) pairs, arm over ref; for
    Q4 the ratio of the two models' pooled gains."""
    def one(a):
        rs = [gd.row(a, b, p) for p, b in keys]
        ms = sum(r["predicted_ms"] for r in rs)
        return sum(r["predicted_n"] for r in rs) / ms if ms else None
    if not keys:
        return None
    r = [one(a) for a in arms]
    if None in r:
        return None
    return r[0] / r[1] if len(r) == 2 else (r[0] / r[1]) / (r[2] / r[3])


def step_cost(gd: Data) -> dict:
    """The first addendum's step: per MTP arm over its counted requests of kept prompts, the mean tokens a
    verification step, the sum of predicted_n less one over the sum of log_draft_calls, and the step's cost, the
    sum of predicted_ms over the sum of log_draft_calls, over its model's time per token without speculation;
    None for an arm with a request whose row lacks the log's counts."""
    out = {}
    for arm in MTP_ARMS:
        rows = [a["row"] for a in gd.tab.values() if a["arm"] == arm and a["tag"] not in gd.out]
        lacks = sum(bool(step_counts_missing(r, arm)) for r in rows)
        base = [a["row"] for a in gd.tab.values() if a["arm"] == BASE[MODEL[arm]] and a["tag"] not in gd.out]
        calls = sum(r.get("log_draft_calls") or 0 for r in rows)
        if lacks or not rows or not calls or not base:
            out[arm] = {"lacks": lacks, "requests": len(rows)}
            continue
        per_token = sum(r["predicted_ms"] for r in base) / sum(r["predicted_n"] for r in base)
        out[arm] = {"lacks": 0, "requests": len(rows),
                    "tokens_a_step": sum(r["predicted_n"] - 1 for r in rows) / calls,
                    "cost": (sum(r["predicted_ms"] for r in rows) / calls) / per_token,
                    "accept_calls": sum(r.get("log_accept_calls") or 0 for r in rows), "draft_calls": calls}
    return out


def phase_i_rows():
    """Phase I's counted requests ({(arm, block, tag): row}, its prompt order), read through
    analysis/n_predictions.py's loader; SystemExit when its run cannot be read."""
    rows, order, _, _ = NP.load_i1()
    return rows, order


def session_diff(this: dict, ref: dict, order: list[str], level: float) -> dict:
    """Per prompt this run's mean log rate over its counted blocks less Phase I's over its own, averaged over the
    prompts with MIN_BLOCKS blocks in both, with a prompt term and each run's block term and Welch-Satterthwaite
    degrees of freedom (analysis/i_report.py's `session_diff`)."""
    per_i: dict = {}
    per_r: dict = {}
    for (p, b), v in this.items():
        per_i.setdefault(p, {})[b] = v
    for (p, b), v in ref.items():
        per_r.setdefault(p, {})[b] = v
    kept = [p for p in order if len(per_i.get(p, {})) >= MIN_BLOCKS and len(per_r.get(p, {})) >= MIN_BLOCKS]
    est = {"docs": kept, "m": None, "lo": None, "hi": None, "level": level}
    bi = sorted({b for p in kept for b in per_i[p]})
    br = sorted({b for p in kept for b in per_r[p]})
    if len(kept) < 2 or len(bi) < 2 or len(br) < 2:
        return est
    dp = [st.mean(per_i[p].values()) - st.mean(per_r[p].values()) for p in kept]
    pbi = [st.mean([per_i[p][b] for p in kept if b in per_i[p]]) for b in bi]
    pbr = [st.mean([per_r[p][b] for p in kept if b in per_r[p]]) for b in br]
    P = len(kept)
    vp, vbi, vbr = st.variance(dp) / P, st.variance(pbi) / len(bi), st.variance(pbr) / len(br)
    se = math.sqrt(vp + vbi + vbr)
    den = vp ** 2 / (P - 1) + vbi ** 2 / (len(bi) - 1) + vbr ** 2 / (len(br) - 1)
    df = se ** 4 / den if den > 0 else P - 1
    m = st.mean(dp)
    lo, hi = A.interval(m, se, df, level)
    est.update(m=m, lo=lo, hi=hi, se=se, df=df)
    return est


def interval_text(e: dict) -> str:
    if e.get("m") is None:
        return "not estimable"
    return f"{ratio(e['m'])} ({ratio(e['lo'])} to {ratio(e['hi'])}, {100 * e['level']:.2f} %), {len(e['docs'])} prompts"


def described(run_dir: Path, data: dict, gd: Data, fam: dict, grades: dict | None, grades_why: str | None) -> None:
    """Phase N's "Described, not judged" and the first addendum's step."""
    tab, out, o, meta = gd.tab, gd.out, gd.order, data["meta"]
    print("\n## Described, not judged")
    print("\n### Pooled beside per prompt (each arm's tokens over its decode time summed over the comparison's pairs)")
    for c in fam["comps"]:
        # over the (prompt, block) pairs the estimate keeps, so that both sit on the same prompts
        kept = set(c["est"]["docs"])
        keys = sorted(k for k in c["vals"] if k[0] in kept)
        print(f"- {c['label']}: per prompt {ratio(c['est']['m'])}, pooled "
              f"{D.fmt(pooled(gd, c['arms'], keys), '.4f')} over {len(keys)} request pairs")
    print("\n### Over the first k tokens of both responses (k the fewer either generated)")
    for c in (fam["q1"], fam["q3"]):
        vals, gone = gd.first_k(*c["arms"])
        print(f"- {c['label']}: {interval_text(estimate(vals, gone, c['level'], o))}")
    print("\n### Each arm's requests")
    kinds = sorted({m["kind"] for m in meta.values() if m.get("kind")})
    for arm in ARMS:
        rows = [a["row"] for a in tab.values() if a["arm"] == arm]
        st_ = [r.get("stream") or {} for r in rows]
        steps = [s.get("steps") for s in st_]
        first_tok = [s[0][4] for s in steps if isinstance(s, list) and s]
        first_ans = [s.get("first_answer_ms") for s in st_]
        last_r = [s.get("last_reasoning_ms") for s in st_]
        print(f"- {arm}: {len(rows)} counted requests; tokens median {D.fmt(median(r['predicted_n'] for r in rows), '.0f')}, "
              f"{sum(r['predicted_n'] >= MAX_TOKENS for r in rows)} reached {MAX_TOKENS:,}; prompt tokens median "
              f"{D.fmt(median(r.get('prompt_n') for r in rows), '.0f')}; median ms to the first streamed token "
              f"{D.fmt(median(first_tok), '.1f')}, to the last reasoning chunk {D.fmt(median(last_r), '.1f')} "
              f"({sum(x is None for x in last_r)} with none), to the first answer chunk {D.fmt(median(first_ans), '.1f')} "
              f"({sum(x is None for x in first_ans)} with none), whole {D.fmt(median(r.get('wall_ms') for r in rows), '.1f')}")
        ended = {k: sum(NP.ended(a["row"]) for a in tab.values() if a["arm"] == arm and meta[a["tag"]].get("kind") == k)
                 for k in kinds}
        tot = {k: sum(1 for a in tab.values() if a["arm"] == arm and meta[a["tag"]].get("kind") == k) for k in kinds}
        print(f"  - ended with answer text: {sum(NP.ended(r) for r in rows)} of {len(rows)}; by kind "
              + ", ".join(f"{k} {ended[k]} of {tot[k]}" for k in kinds))
        dn = sum(r.get("draft_n") or 0 for r in rows)
        da = sum(r.get("draft_n_accepted") or 0 for r in rows)
        if DEPTH[arm]:
            print(f"  - drafted tokens accepted: {da} of {dn} ({D.fmt(da / dn if dn else None, '.4f')})")
    print("\n### Acceptance by draft position (each request's own `acc per pos` line, the mean over requests)")
    for arm in MTP_ARMS:
        got, missing = [], 0
        for (rnd, a, b), rec in data["records"].items():
            if a != arm:
                continue
            acc = M.request_acceptance(rec, arm)
            for x in tab.values():
                if (x["round"], x["arm"], x["block"]) == (rnd, a, b):
                    shares, _ = acc.get((x["instance"], x["tag"]), (None, None))
                    if shares is None:
                        missing += 1
                    else:
                        got.append(shares)
        means = [D.fmt(st.mean(s[i] for s in got), '.3f') for i in range(DEPTH[arm])] if got else None
        print(f"- {arm}: {', '.join(means) if means else '-'} over {len(got)} requests, {missing} not read")
    print("\n### A step's tokens and cost (the first dated addendum; the log's step counts)")
    for arm, x in step_cost(gd).items():
        if "cost" not in x:
            print(f"- {arm}: not reported: {x['lacks']} of its {x['requests']} counted requests lack the log's "
                  f"step counts" if x["lacks"] else f"- {arm}: not reported: no step counted")
            continue
        print(f"- {arm}: {x['tokens_a_step']:.4f} tokens a verification step, a step costing {x['cost']:.4f} times "
              f"its model's time per token without speculation, over {x['requests']} requests; draft calls "
              f"{x['draft_calls']}, of which with a draft {x['accept_calls']}")
    print("\n### Each depth's text against no speculation, within each model")
    for m in NP.MODELS:
        for d in NP.DEPTHS:
            a, base = NP.arm(m, d), BASE[m]
            same = seen = 0
            for t in o:
                pairs = [(gd.row(a, b, t), gd.row(base, b, t)) for b in range(REPEATS)]
                pairs = [(x, y) for x, y in pairs if x and y]
                if not pairs:
                    continue
                seen += 1
                same += all(NP.text(x) == NP.text(y) for x, y in pairs)
            print(f"- {a}: the same text as {base} in every block in {same} of {seen} prompts")
    print("\n### Every comparison by kind, and over the prompts whose every response ended")
    by_tag: dict = {}
    for a in tab.values():
        by_tag.setdefault(a["tag"], []).append(a["row"])
    ended_all = [t for t in o if t not in out and by_tag.get(t) and all(NP.ended(r) for r in by_tag[t])]
    for c in fam["comps"]:
        parts = [f"{k} {ratio(mean(v for (p, _), v in c['vals'].items() if meta[p].get('kind') == k))}"
                 for k in kinds]
        sub = {k: v for k, v in c["vals"].items() if k[0] in ended_all}
        e = G.estimate(sub, c["level"], [], min_blocks=MIN_BLOCKS, min_docs=2, units=tuple(ended_all))
        print(f"- {c['label']}: " + "; ".join(parts) + f"; over the {len(ended_all)} prompts whose every response "
              f"ended {interval_text(e)}")
    print("\n### Each Qwen4 arm against Phase I's arm of the same depth (a change of build and session together)")
    try:
        irows, iorder = phase_i_rows()
    except SystemExit as e:
        print(f"- not computed: {e}")
    else:
        for d in (0, *NP.DEPTHS):
            a = NP.arm("qwen4", d)
            this = {(p, b): v for (p, b), v in gd.build(lambda p, b, a=a: gd.lr(a, b, p))[0].items()}
            ref = {(t, b): D.rate(r) for (x, b, t), r in irows.items() if x == NP.I_ARM[d]}
            print(f"- {a} against {NP.I_ARM[d]}: {interval_text(session_diff(this, ref, o, NP.Q1_LEVEL))}")
    print("\n### The grades (analysis/n_grade.py, RUN_DIR/n_grade.json)")
    if grades is None:
        print(f"- refused: {grades_why}")
    else:
        cg = counted_grades(grades, tab)
        for arm in ARMS:
            gs = [(k, x) for k, x in sorted(cg.items()) if k[0] == arm]
            wall = {k: tab[k]["row"].get("wall_ms") or 0 for k, _ in gs}
            g8 = [(k, x) for k, x in gs if x.get("kind") == "gsm8k"]
            he = [(k, x) for k, x in gs if x.get("kind") == "humaneval"]
            n_s, n_l = sum(bool(x.get("strict")) for _, x in g8), sum(bool(x.get("lenient")) for _, x in g8)
            n_p = sum(bool(x.get("passed")) for _, x in he)

            def per(sel, n):
                return f"{sum(wall[k] for k, _ in sel) / n / 1000:.1f} s" if n else "-"
            print(f"- {arm}: GSM8K strict {n_s} and lenient {n_l} of {len(g8)}, time per correct response "
                  f"{per(g8, n_s)} and {per(g8, n_l)}; HumanEval passed {n_p} of {len(he)}, time per correct response "
                  f"{per(he, n_p)}")
            for k, x in g8:
                if bool(x.get("strict")) != bool(x.get("lenient")):
                    print(f"  - the readings disagree: rep{k[1]} {k[2]}: {json.dumps(x.get('tail') or '')}")
        print(f"- counted requests graded: {len(cg)}; graded responses read: {len(grades['graded'])}")
    print("\n### The files' bits per weight (docs/weights/n_files.json)")
    fl = NP.files()
    for m in NP.MODELS:
        gr = fl[m]["groups"]
        print(f"- {NP.NAME[m]}: " + "; ".join(f"{k} {NP.bpw(gr[k]):.2f}" for k in sorted(gr)))
    print("\n### Clocks, power and memory in decode windows")
    samples = D.telemetry(run_dir)
    if not samples:
        print("- telemetry.csv is missing or unreadable")
    else:
        win = GM.windows(tab, data["records"])
        for arm in ARMS:
            dec = [s for key, (dw, _) in win.items() if tab[key]["arm"] == arm for s in GM.in_span(samples, *dw)]
            print(f"- {arm}: SM {D.fmt(mean(s['sm'] for s in dec), '.0f')} MHz, {D.fmt(mean(s['w'] for s in dec), '.0f')} "
                  f"W, power cap in {sum(s['cap'] for s in dec)} of {len(dec)} samples, peak memory on the card "
                  f"{D.fmt(max((s['mem'] for s in dec), default=None), '.0f')} MiB")


# ---- the reading ---------------------------------------------------------------------
def row_of(c: dict) -> str:
    e = c["est"]
    ci = f"{ratio(e['lo'])} to {ratio(e['hi'])}" if e["m"] is not None else "-"
    word = c["verdict"] if c["judged"] else f"not judged: {c['why']}"
    return (f"| {c['label']} | {len(e['docs'])} | {e.get('blocks', '-')} | {ratio(e['m'])} | {ci} "
            f"({100 * c['level']:.2f} %) | {D.fmt(e['df'], '.1f')} | {word} |")


def decision_lines(fam: dict, kn: str, failing: set, gated: bool) -> list[str]:
    """What the README says ("Decision"); none of it changes a setting of later phases."""
    if gated:
        return ["no verdicts in this run: the README reports none of its comparisons"]
    if kn != "holds":
        return [f"the known negative {'fails' if kn == 'fails' else 'is not judged'}: no other verdict; the build and "
                f"harness are examined and the next step is a registered rerun"]
    out = []
    if fam["both"]:
        out.append(f"Qwen4's file decodes {fam['both']} than Qwen3.6's on this host and build, both without "
                   f"speculation and at their settings")
    else:
        out.append(f"Q1 {fam['q1']['verdict'] or 'not judged'}, Q3 {fam['q3']['verdict'] or 'not judged'}: no "
                   f"comparison of the two models as a whole")
    s = fam["setting"]
    c2 = fam["q2"][("qwen4", 2)]
    if not (c2["judged"] and c2["verdict"] == "faster") or s["qwen4"] == 3:
        out.append(f"Qwen4 on this build: depth 2 {c2['verdict'] or 'not judged'} against no speculation, setting "
                   f"{setting_name(s['qwen4'])}, reported beside Phases M and I as a result on another build")
    out.append("Qwen3.6's gains: " + "; ".join(
        f"depth {d} {ratio(fam['q2'][('qwen36', d)]['est']['m'])} ({fam['q2'][('qwen36', d)]['verdict'] or 'not judged'})"
        for d in NP.DEPTHS) + f"; its setting {setting_name(s['qwen36'])}")
    q4 = fam["q4"]
    out.append("Q4, a statement about these files' MTP layers: "
               + (f"Qwen4's gain {q4['verdict']} ({ratio(q4['est']['m'])})" if q4["judged"] else
                  f"not judged ({q4['why']})"))
    for a in sorted(failing):
        out.append(f"{a} fails the crash rule: its comparisons are not judged")
    return out


def analyse(run_dir: Path, data: dict) -> dict:
    """Everything the report prints, computed before any of it is printed."""
    tab = table(data["attempts"])
    out = left_out(tab)
    gd = Data(tab, out, data["order"])
    why = gates(run_dir, data)
    rule = crash_rule(data["attempts"])
    failing = {a for a, r in rule.items() if r["failing"]}
    kn = known_negative(tab, data["order"])
    gated = bool(why)
    fam = families(gd, failing, gated, kn["state"])
    grades, grades_why = read_grades(run_dir)
    if grades is not None:
        grades_why = grades_problem(grades, tab, data["meta"])
        if grades_why:
            grades = None
    return {"tab": tab, "out": out, "gd": gd, "why": why, "rule": rule, "failing": failing, "kn": kn,
            "gated": gated, "fam": fam, "preds": predictions(fam, kn, gated, data.get("material")),
            "grades": grades, "grades_why": grades_why}


def reading(run_dir: Path, data: dict) -> int:
    R = analyse(run_dir, data)
    tab, out, kn, fam = R["tab"], R["out"], R["kn"], R["fam"]
    attempts = data["attempts"]
    print(f"# Phase N, {run_dir.name}: {len(tab)} of {REPEATS * len(ARMS) * len(data['order'])} requests counted")
    for n in data["notes"]:
        print(f"- {n}")
    print("\n## Requests")
    for a in attempts:
        if a["answered"] and not a["ok"]:
            print(f"- not counted: {a['round']} {a['arm']} rep{a['block']} {a['tag']} attempt {a['attempt']}: {a['why']}")
    missing = [(a, b, t) for b in range(REPEATS) for a in ARMS for t in data["order"] if (a, b, t) not in tab]
    print(f"- requests with no counted attempt after both retry rounds: {len(missing)}"
          + (f" ({', '.join(f'{a} rep{b} {t}' for a, b, t in missing[:40])}{' ...' if len(missing) > 40 else ''})"
             if missing else ""))
    print(f"- prompts left out for a counted request with fewer than {A.MIN_TOKENS} tokens or an end other than "
          f"length or stop: {sorted(out) or 'none'}")

    print("\n## Crashes")
    crashes = [a for a in attempts if a["crash"] is not None]
    for a in crashes:
        c = a["crash"]
        cls = crash_counts_as(c, a["arm"])
        print(f"- {a['round']} {a['arm']} rep{a['block']} {a['tag']} attempt {a['attempt']} instance {a['instance']}: "
              f"class {cls or 'unreadable kernel log, left out of the baseline count'}, {c.get('error')}, "
              f"{a['tokens']} prompt tokens, Xid lines {c.get('xid_lines')}")
    print("\nBy arm and class (as counted):")
    for arm in ARMS:
        n = {k: sum(1 for a in crashes if a["arm"] == arm and crash_counts_as(a["crash"], arm) == k)
             for k in ("P", "D", "O", None)}
        print(f"- {arm}: P {n['P']}, D {n['D']}, O {n['O']}, unreadable (baseline) {n[None]}")
    print("\n### The crash rule (D and O crashes, weighted by the prompt tokens sent, each MTP arm against its own "
          "model's baseline)")
    for arm, r in R["rule"].items():
        print(f"- {arm} against {r['against']}: {r['own']} own crashes against the baseline's {r['base']}; tokens "
              f"{r['tokens']:,} against {r['base_tokens']:,} (share {D.fmt(r['share'], '.4f')}); p "
              f"{D.fmt(r['p'], '.4f')}: {'FAILING' if r['failing'] else 'not failing'}")
    xids = data["xids"]
    print(f"\nEvery Xid line in kernel.log: {'kernel.log not read' if xids is None else len(xids)}")
    for _, _, _, line in xids or []:
        print(f"    {line}")

    if R["why"]:
        print("\nNo verdicts: " + "; ".join(R["why"]) + ".")
    print("\n## The known negative")
    print(f"- {kn['state']}: {len(kn['differing'])} of {kn['judged']} judged pairs of arm and prompt differ between "
          f"blocks (at most {100 * NP.KN_SHARE:g} % of those judged may); pairs not judged (fewer than {MIN_BLOCKS} blocks "
          f"counted) by arm: " + ", ".join(f"{a} {n}" for a, n in kn["not_judged"].items()))
    for a, t in kn["differing"]:
        print(f"  - differs: {a} {t}")
    if R["gated"]:
        print("- not a verdict: no verdicts in this run")
    print("\n## The families")
    print("| comparison | prompts | blocks | ratio | interval | df | verdict |")
    print("|---|---|---|---|---|---|---|")
    for c in fam["comps"]:
        print(row_of(c))
    print("\n## Each model's setting (Phase A's rule, n_predictions' `choose`)")
    for m in NP.MODELS:
        el = [d for d in NP.DEPTHS if fam["eligible"][m][d]]
        print(f"- {NP.NAME[m]}: eligible depths {', '.join(map(str, el)) or 'none'}; the choice "
              f"{fam['choice'][m]['verdict'] or 'not judged'}; setting {setting_name(fam['setting'][m])}")
    print(f"- Q1 and Q3 together: {fam['both'] or 'no statement about both'}")
    print("- Q3 is read with this in mind: each model's setting is chosen on this run's data, which favours the arm "
          "chosen")
    print("- Q4 is read with this in mind: the depths compared were chosen on this run's data, which favours each "
          "model's gain; it compares these two files' MTP layers, which unsloth quantised differently, not the two "
          "models' heads at equal precision")
    print("\n## Decision (none: every outcome leaves later phases' settings as they are)")
    for line in decision_lines(fam, kn["state"], R["failing"], R["gated"]):
        print(f"- the README says: {line}")
    print("\n## Predictions")
    for name, res in R["preds"]:
        print(f"- {name}: {res}")
    described(run_dir, data, R["gd"], fam, R["grades"], R["grades_why"])
    if R["grades"] is None:
        print(f"\nThe grades were refused: {R['grades_why']}.")
    return 1 if (R["gated"] or R["grades"] is None) else 0


def main(argv: list[str]) -> int:
    if argv[:1] == ["--retries"]:
        if len(argv) != 3 or argv[1] not in ("1", "2"):
            print("usage: n_report.py --retries 1|2 RUN_DIR", file=sys.stderr)
            return 2
        for arm, b, tags in retries(Path(argv[2]), int(argv[1])):
            print(f"{arm} {b} {','.join(tags)}")
        return 0
    if len(argv) != 1 or argv[0].startswith("-"):
        print("usage: n_report.py RUN_DIR | --retries 1|2 RUN_DIR", file=sys.stderr)
        return 2
    run_dir = Path(argv[0])
    try:
        data = load(run_dir)
    except SystemExit as e:
        # the loader's refusal: a run it cannot read, no verdicts
        print(f"\nNo verdicts: {e}.")
        return 1
    except Exception:  # noqa: BLE001 - a crash is the report's, never a result: its own status
        return crashed()
    # the whole report is written to a buffer and printed only once it is complete: a crash, or a SystemExit
    # from anything it reads after the loader, leaves nothing on standard output and exits CRASHED
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            rc = reading(run_dir, data)
    except (Exception, SystemExit):  # noqa: BLE001
        return crashed()
    sys.stdout.write(buf.getvalue())
    return rc


def crashed() -> int:
    traceback.print_exc(file=sys.stderr)
    print(f"n_report.py crashed: exit {CRASHED}, not a report", file=sys.stderr)
    return CRASHED


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
