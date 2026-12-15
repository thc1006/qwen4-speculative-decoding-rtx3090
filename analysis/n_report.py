"""Phase N's reading of a run's records, as far as the harness needs it
(bench/N_HARNESS.md, items 2, 3 and 7).

    python3 analysis/n_report.py --retries N results/n1_<stamp>
        the requests bench/run_d.sh sends again in retry round N (1 after the
        square, 2 after the first round): one line per arm-run, `ARM BLOCK
        TAG,TAG,...`, the arm-run's requests with no counted attempt so far, in
        the prompt file's order. An arm-run whose round-N directory exists has
        run that round and is not listed again.

The report itself (the families, the decision, the predictions, the described
figures, reproduced byte for byte from a run's directory) is not written yet:
it is written, and reviewed, before the run's data is read. What is here is what
decides whether a request counts, which the retry rounds need during the run,
and it is the report's loader.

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

import hashlib
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "bench"))
import a_report as A  # noqa: E402
import d_report as D  # noqa: E402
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
    if man.get("runner_sha256") != hashlib.sha256((ROOT / "bench" / "retest_runner.py").read_bytes()).hexdigest():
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


def main(argv: list[str]) -> int:
    if argv[:1] == ["--retries"]:
        if len(argv) != 3 or argv[1] not in ("1", "2"):
            print("usage: n_report.py --retries 1|2 RUN_DIR", file=sys.stderr)
            return 2
        for arm, b, tags in retries(Path(argv[2]), int(argv[1])):
            print(f"{arm} {b} {','.join(tags)}")
        return 0
    print("usage: n_report.py --retries 1|2 RUN_DIR (the report is not written yet)", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
