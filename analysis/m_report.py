"""Phase M's reading, as PREREGISTRATION.md fixes it (Phase M, "Rules" to
"Predictions").

    python3 analysis/m_report.py results/m1_<stamp>
    python3 analysis/m_report.py --retries N results/m1_<stamp>
        the requests bench/run_d.sh sends again in retry round N (1 after the
        square, 2 after the first round): one line per arm-run, `ARM BLOCK
        TAG,TAG,...`, the arm-run's requests with no counted attempt so far, in
        the prompt file's order. An arm-run whose round-N directory exists has
        run that round and is not listed again.

One 10 x 10 Williams square on the #33778 build: on the old file
`baseline-pr33778` and `spec-mtpe-nN-pr33778` for N = 1 to 3, on the new file
(an arm whose name ends with `-mtp1207`, analysis/d_report.py's `split_model`)
`baseline-pr33778-mtp1207` and `spec-mtpe-nN-pr33778-mtp1207` for N = 1 to 5.
Each arm-run sends the 100 prompts of bench/prompts/h_prompts.jsonl, and a crash
ends the request it hit, not the arm-run.

The estimator is analysis/h_report.py's (g_report's `estimate` over prompts): a
prompt is kept with four blocks in which both of its requests counted (for the
head and the switch, all four), and a comparison is judged with at most ten of
the 100 prompts left out or short. The planning definitions are
analysis/m_predictions.py's and are imported, not restated: the arms, the
levels, and `remainder()`, the guard's r. The families, each read alone:

- the known negative, `baseline-pr33778-mtp1207` against `baseline-pr33778`:
  its rate part per block over prompts, the 90 % interval within 0.99 to 1.01;
  its text part over every prompt, a left-out one included, a prompt judged with
  four blocks in which both baselines counted, and its two baselines differing
  when their texts differ in every such block (`text_part`);
- the positive control, each new MTP arm against the new baseline, 99 %; a
  depth is eligible when its lower bound is above 1.01;
- the head, Phase H's difference in differences at depths 1 to 3, 98.33 %, with
  the guard on the registered side for each direction of k (`head_verdict`);
- the choice, Phase A's rule among the new file's depths (`choose`);
- the post's claim, depths 3, 4 and 5 against depth 2, 98.33 %;
- the switch, the new file's setting against `spec-mtpe-n2-pr33778` as a
  difference in differences, 95 %, the guard on the old file's side whatever k
  (`shown_slower_old_side`).

unsloth's account is read from each request's own `acc per pos` line in its
part of its server's log (`log_parts`, `request_acceptance`), never from the
server's lifetime `#acc rate/pos` line.

The report never stops on a run it cannot judge: it prints "No verdicts: ..."
with the reasons, and exits 1.
"""
from __future__ import annotations

import hashlib
import math
import re
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import a_report as A  # noqa: E402
import d_report as D  # noqa: E402
import g_more as GM  # noqa: E402
import g_report as G  # noqa: E402
import h_report as H  # noqa: E402
import m_predictions as MP  # noqa: E402

HB = H.HB

RUN = "m1"
SEED = D.RUNS[RUN]["seed"]
ARMS = tuple(D.RUNS[RUN]["arms"])
REPEATS = D.RUNS[RUN]["repeats"]
ALT = H.ALT
# the planning script's names and levels are the report's
assert ARMS == MP.ARMS and SEED == MP.SEED and REPEATS == 10
OLD_BASE, NEW_BASE = MP.OLD_BASE, MP.NEW_BASE
OLD, NEW = MP.OLD, MP.NEW
DEPTHS, HEAD_DEPTHS, CLAIM_DEPTHS = MP.DEPTHS, MP.HEAD_DEPTHS, MP.CLAIM_DEPTHS
SWITCH_OLD = OLD[2]                    # Phase H's setting, the old file at depth 2
STORY_DEPTH = 3                        # unsloth's three draft tokens
PROMPT_REL = H.PROMPT_REL
PROMPT_FILE = H.PROMPT_FILE
ROUNDS = G.ROUNDS
MIN_TOKENS = A.MIN_TOKENS
MAX_TOKENS = MP.CAP
MIN_BLOCKS = MP.MIN_BLOCKS             # 4 of the ten blocks
MAX_OUT = 10
ALPHA = MP.ALPHA
KN_LEVEL = MP.KN_LEVEL
KN_LO, KN_HI = H.KN_LO, H.KN_HI
PC_LEVEL = MP.PC_LEVEL                 # 99 %
HEAD_LEVEL = MP.HEAD_LEVEL             # 98.33 %
CLAIM_LEVEL = MP.CLAIM_LEVEL           # 98.33 %
SWITCH_LEVEL = MP.SWITCH_LEVEL         # 95 %
WORTH_IT = math.log(MP.WORTH)          # log 1.01: eligibility
NEAR_BEST = math.log(MP.NEAR)          # log 0.98: the choice
STORY_TOL = MP.STORY_TOL               # 0.03
COLLAPSE = D.COLLAPSE
CPUS = G.CPUS
SHOWN_SLOWER = "more than 2 % slower"
NO_SPEC = "no speculation"


def depth_of(arm: str) -> int:
    return 0 if D.is_baseline(arm) else D.depth(arm)


def is_new(arm: str) -> bool:
    return D.split_model(arm)[1]


# ---- the registration ---------------------------------------------------------------
def phase_m_section(text: str) -> str:
    """Phase M's section: from its `## Phase M:` heading to the next `## ` heading,
    its `### ` addenda included, as bench/run_d.sh cuts it; "" when there is none."""
    m = re.search(r"^## Phase M:.*?(?=^## |\Z)", text, re.M | re.S)
    return m.group(0) if m else ""


def section() -> str:
    """Phase M's section, its lines joined, as bench/run_d.sh joins them."""
    return HB.joined(phase_m_section(D.read_text(ROOT / "PREREGISTRATION.md") or ""))


def registered_prompt_sha() -> str | None:
    got = re.findall(r"`bench/prompts/h_prompts\.jsonl`, sha256 `([0-9a-f]{64})`", section())
    return got[0] if len(got) == 1 else None


def registered_record_sha() -> str | None:
    got = HB.REGISTERED.findall(section())
    return got[0] if len(got) == 1 else None


def registered_limit() -> int | None:
    """The hang's limit as bench/run_d.sh reads it from Phase M's section."""
    reg = section()
    lines = re.findall(r"`BENCH_REQUEST_LIMITS=all:([0-9]+)`", reg)
    if reg.count("BENCH_REQUEST_LIMITS") != len(lines):
        return None
    if lines:
        return int(lines[-1])
    said = re.findall(r"A request unanswered within ([0-9]+) s while its server lives is a hang", reg)
    return int(said[0]) if len(said) == 1 else None


NEW_FILE = re.compile(r"`(models/UD-IQ4_XS-mtp1207/[A-Za-z0-9_.-]+-00001-of-00002\.gguf)`, sha256 `([0-9a-f]{64})`, "
                      r"([0-9,]+) bytes")


def registered_new_file() -> tuple[str, str, int] | None:
    """(path, sha256, bytes) of the new file's first split, as bench/run_d.sh reads it: once."""
    got = NEW_FILE.findall(section())
    return (got[0][0], got[0][1], int(got[0][2].replace(",", ""))) if len(got) == 1 else None


def registered_new_files() -> dict:
    """{(directory, file name): sha256} the new file's splits must hash to: its first
    split's registered sha256, and the old revision's second split's (one inode)."""
    new = registered_new_file()
    reg = D.registered_target()
    if new is None or len(reg) != 2:
        return {}
    d, name = Path(new[0]).parent.name, Path(new[0]).name
    out = {(d, name): new[1]}
    for k, (_, sha) in reg.items():
        if k != name:
            out[(d, k)] = sha
    return out


def registered_numbers() -> dict:
    """The predictions' numbers and statements, read from the registration's text."""
    reg = section()
    out = {}
    m = re.search(r"The old arms at depths 1 and 2 round to ([0-9.]+) and ([0-9.]+) over the old baseline", reg)
    if m:
        out["2old"] = {OLD[1]: float(m.group(1)), OLD[2]: float(m.group(2))}
    m = re.search(r"Ratios to the new baseline, point estimates rounded to two decimals: depth 1 ([0-9.]+), depth 2 "
                  r"([0-9.]+) to ([0-9.]+), depth 3 ([0-9.]+) to ([0-9.]+)\.", reg)
    if m:
        v = [float(x) for x in m.groups()]
        out[3] = {NEW[1]: (v[0], v[0]), NEW[2]: (v[1], v[2]), NEW[3]: (v[3], v[4])}
    m1 = re.search(r"at depth 1 it rounds to ([0-9.]+) to ([0-9.]+), and whether", reg)
    m23 = re.search(r"At depth 2 it rounds to ([0-9.]+) to ([0-9.]+) and at depth 3 to ([0-9.]+) to ([0-9.]+), "
                    r"each shown faster", reg)
    if m1 and m23:
        v = [float(x) for x in m23.groups()]
        out[4] = {1: (float(m1.group(1)), float(m1.group(2))), 2: (v[0], v[1]), 3: (v[2], v[3])}
    m = re.search(r"Phase A's rule on the new head chooses depth (\d)", reg)
    if m:
        out[5] = int(m.group(1))
    if "The post's claim fails: depth 3 is shown faster than depth 2" in reg:
        out[6] = True
    if re.search(r"unsloth's account at depth 3 fails at position 1 \(S: [-0-9.]+\) and holds at positions 2 and 3",
                 reg):
        out[7] = True
    if "The switch does not show the new file slower" in reg:
        out[8] = True
    return out


def read_builds() -> tuple[dict | None, str | None]:
    sha = registered_record_sha()
    if sha is None:
        return None, "Phase M's section gives the builds' record's sha256 other than once"
    try:
        return HB.read_record(sha, ROOT), None
    except HB.RecordError as e:
        return None, f"bench/h_builds.py refuses the builds' record: {e}"


# ---- one server's log, one request's part -------------------------------------------
NEW_PROMPT = re.compile(r"\| task (\d+) \| new prompt, .*?task\.n_tokens = (\d+)")
# the request's own line (tools/server/server-context.cpp's print_timing), not the server's
# lifetime `#acc rate/pos` on the statistics line
ACC_PER_POS = re.compile(r"\| task (\d+) \|\s+acc per pos = \(([^)]*)\)")
DRAFT_ACCEPTANCE = re.compile(r"\| task (\d+) \| draft acceptance = [0-9.]+ \(\s*(\d+) accepted /\s*(\d+) generated\)")


def log_parts(text: str) -> list[dict]:
    """Each request's part of a server log, in order, as the runner's
    `g_request_segments` cuts it: from its `new prompt` line to the line before the
    next one. Per part: its task, task.n_tokens, the `acc per pos` lines of its own
    task (each a list of shares), and its own task's `draft acceptance` counts
    (accepted, generated)."""
    lines = text.splitlines()
    opens = [(i, m) for i, x in enumerate(lines) for m in [NEW_PROMPT.search(x)] if m]
    out = []
    for j, (i, m) in enumerate(opens):
        end = opens[j + 1][0] if j + 1 < len(opens) else len(lines)
        task = m.group(1)
        acc, drafts = [], []
        for x in lines[i:end]:
            a = ACC_PER_POS.search(x)
            if a and a.group(1) == task:
                acc.append([float(v) for v in a.group(2).split(",") if v.strip()])
            d = DRAFT_ACCEPTANCE.search(x)
            if d and d.group(1) == task:
                drafts.append((int(d.group(2)), int(d.group(3))))
        out.append({"task": int(task), "n_tokens": int(m.group(2)), "acc": acc, "drafts": drafts})
    return out


def part_shares(part: dict | None, row: dict, depth: int) -> tuple[list[float] | None, str | None]:
    """(shares by draft position, None) from a request's own part of the log, or
    (None, why): its part must exist and be the one the runner paired with it (its
    task.n_tokens the row's `log_n_tokens`), hold one `acc per pos` line of its
    task with one share a position, and, when it gives its drafts, the row's."""
    if part is None:
        return None, "no part of its server's log"
    if isinstance(row.get("log_n_tokens"), int) and part["n_tokens"] != row["log_n_tokens"]:
        return None, f"its part of the log is a prompt of {part['n_tokens']} tokens, its row's {row['log_n_tokens']}"
    if len(part["acc"]) != 1:
        return None, f"its part of the log holds {len(part['acc'])} `acc per pos` lines of its task, not one"
    if len(part["acc"][0]) != depth:
        return None, f"its `acc per pos` line gives {len(part['acc'][0])} positions, not {depth}"
    t = row.get("timings") or {}
    acc, gen = t.get("draft_n_accepted", row.get("draft_n_accepted")), t.get("draft_n", row.get("draft_n"))
    if len(part["drafts"]) == 1 and isinstance(acc, int) and isinstance(gen, int) and part["drafts"][0] != (acc, gen):
        return None, (f"its part of the log gives {part['drafts'][0][0]} of {part['drafts'][0][1]} drafts accepted, "
                      f"its response {acc} of {gen}")
    return part["acc"][0], None


def request_acceptance(rec: dict, arm: str) -> dict:
    """{(instance, tag): (shares or None, why or None)} for an arm-run's answered
    requests: each instance's rows paired with its log's parts after the warm-up's,
    in order, as the runner pairs them (each row's own part, `log_n_tokens` the
    check that it is)."""
    out = {}
    rows = rec.get("rows") or []
    n = depth_of(arm)
    for s in rec.get("servers") or []:
        k = s.get("instance")
        mine = [r for r in rows if r.get("server_instance") == k]
        if not mine:
            continue
        text = D.read_text(Path(rec.get("_dir", ".")) / str(s.get("server_log") or "")) if s.get("server_log") \
            else None
        if text is None:
            for r in mine:
                out[(k, r.get("tag"))] = (None, "its server's log cannot be read")
            continue
        body = log_parts(text)[1:]
        for j, r in enumerate(mine):
            out[(k, r.get("tag"))] = part_shares(body[j] if j < len(body) else None, r, n)
    return out


# ---- one server, one request --------------------------------------------------------
def arm_file(man: dict, arm: str) -> str | None:
    """The model file an arm's server loads, as the manifest names it."""
    return man.get("alt_target") if is_new(arm) else man.get("target")


def same_path(a, b) -> bool:
    return isinstance(a, str) and isinstance(b, str) and bool(a) and Path(a) == Path(b)


def server_problem(srv: dict, arm: str, man: dict, want: dict | None, mapped0) -> str | None:
    """Why a server's answered requests do not count, or None: Phase H's checks of a
    counted request's server on the #33778 build, and its arm's own file, named by
    its log as the model it loads and, in an MTP arm, as the file its draft context
    is created against; a baseline creates none."""
    why = H.server_problem(srv, arm, man, want, mapped0)
    if why:
        return why
    ident = srv.get("server_identity") or {}
    f = arm_file(man, arm)
    if not same_path(ident.get("model_path"), f):
        return f"its server log names the model {ident.get('model_path')!r}, not its arm's file {f!r}"
    draft = ident.get("mtp_draft_model")
    if D.is_mtp(arm):
        if not same_path(draft, f):
            return f"its log creates the MTP draft context against {draft!r}, not its arm's file {f!r}"
    elif draft:
        return f"a baseline whose log creates an MTP draft context, against {draft!r}"
    return None


# ---- the run ------------------------------------------------------------------------
def manifest_problems(man: dict, where: str, order: list[str], arms: list[str], limit: int | None,
                      square: bool, block: int | None = None) -> list[str]:
    """Every field of a manifest that differs from the registered run, the prompt
    file, the build and the model files aside (`material_problems`)."""
    want = {k: v for k, v in A.MANIFEST.items() if k not in ("prompt_set_sha256", "n_prompts", "prompt_set")}
    sb = man.get("server_bin") if isinstance(man.get("server_bin"), dict) else {}
    want.update({"prompt_set": "h100", "ctx": str(D.CTX), "common_args": list(A.COMMON), "hardcap_suffix": None,
                 "arms": {a: D.flags_of(a) for a in arms}, "arm_concurrency": {a: 1 for a in arms},
                 "arm_ctx": {a: str(D.CTX) for a in arms}, "load_pilot": False, "port": D.PORT, "kv": "q8_0",
                 "resume": True, "graph_debug": False, "pilot_set": None, "registered_tags": order,
                 "prompt_file": PROMPT_REL, "bin_suffix": f"-{ALT}", "arm_build": {a: ALT for a in arms},
                 "arm_server_bin": {a: sb.get(ALT) for a in arms},
                 "request_limits": {"all": limit} if limit is not None else "a registered limit",
                 "max_tokens": MAX_TOKENS, "model_suffix": D.MODEL_SUFFIX,
                 "arm_target": {a: arm_file(man, a) for a in arms}})
    if square:
        want.update({"schedule_seed": SEED, "order_mode": "williams", "repeats": REPEATS, "only_tags": None,
                     "block": None, "n_prompts": len(order)})
    else:
        want.update({"order_mode": "cyclic", "repeats": 1, "block": block})
    out = [f"{where} manifest {k} is {man.get(k)!r}, the registration {v!r}" for k, v in want.items()
           if man.get(k) != v]
    if "stream" in man:
        out.append(f"{where} manifest streams its requests")
    if set(sb) != set(H.BUILDS):
        out.append(f"{where} manifest server_bin is {man.get('server_bin')!r}, not one binary for each of {H.BUILDS}")
    if not square and not (man.get("only_tags") and all(t in order for t in man["only_tags"])):
        out.append(f"{where} manifest only_tags is {man.get('only_tags')!r}, not tags of the registered list")
    gate = man.get("crash_gate")
    if not (isinstance(gate, list) and gate[:3] == ["bash", "bench/gpu_state.sh", "--expect-zeroed"]
            and len(gate) == 4 and gate[3] == man.get("offsets_zeroed")):
        out.append(f"{where} crash gate is {gate!r}, not the zeroed check against the clocks recorded at the zeroing")
    return out


def model_problems(man: dict, where: str) -> list[str]:
    """Where a manifest's model files are not the registered ones: the old file's
    splits (the registration's host section), the new file at the path Phase M's
    section gives with its splits' sha256, and every arm's server pointed at its file."""
    out = []
    if Path(man.get("target") or "").name != A.TARGET_NAME or Path(man.get("target") or "").parent.name != "UD-IQ4_XS":
        out.append(f"{where} target is {man.get('target')!r}")
    reg = D.registered_target()
    got = {Path(x.get("path") or "").name: x.get("sha256") for x in man.get("target_files") or []}
    if not reg or got != {k: v[1] for k, v in reg.items()}:
        out.append(f"{where} target files hash to {got}, the registration {({k: v[1] for k, v in reg.items()})}")
    new = registered_new_file()
    alt = man.get("alt_target") or ""
    if new is None:
        out.append("Phase M's section gives the new model file's path, sha256 and size other than once")
    elif Path(alt).parts[-2:] != Path(new[0]).parts[-2:]:
        out.append(f"{where} alt_target is {alt!r}, not the registered {new[0]}")
    want = registered_new_files()
    got = {(Path(x.get("path") or "").parent.name, Path(x.get("path") or "").name): x.get("sha256")
           for x in man.get("alt_target_files") or []}
    if not want or got != want:
        out.append(f"{where} the new file's splits hash to {got}, the registration {want}")
    return out


def load(run_dir: Path) -> dict:
    """Every attempt of every request, each marked counted or not, with the run's
    problems; SystemExit when the square's manifest cannot be read."""
    problems, material, notes = [], [], []
    man = D.read_json(run_dir / "sq1" / "manifest.json")
    if not isinstance(man, dict):
        raise SystemExit(f"{run_dir}/sq1/manifest.json is missing or not JSON")
    order, meta = H.prompt_meta()
    reg_prompt, reg_record = registered_prompt_sha(), registered_record_sha()
    if reg_prompt is None:
        material.append("Phase M's section gives the prompt file's sha256 other than once")
    if hashlib.sha256(PROMPT_FILE.read_bytes()).hexdigest() != reg_prompt:
        material.append(f"{PROMPT_REL} in this tree is not the registered file")
    builds, why = read_builds()
    want = H.expected(builds) if builds is not None else None
    tree = builds[ALT].get("tree") if builds is not None else None
    if builds is None:
        material.append(why)
    limit = registered_limit()
    if limit is None:
        problems.append("Phase M's section gives no single request limit")
    problems += manifest_problems(man, "sq1", order, list(ARMS), limit, square=True)
    material += H.material_problems(man, "sq1", want, tree, reg_prompt, reg_record)
    material += model_problems(man, "sq1")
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
                    material += H.material_problems(rman, f.parent.name, want, tree, reg_prompt, reg_record)
                    material += model_problems(rman, f.parent.name)
                    keys = ("target_sha256", "target_files", "alt_target", "alt_target_files")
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
    # the first #33778 server's mapped objects, the reference for every server; the two
    # files are mapped by the servers of their own arms, so a model file is no shared object
    first = [(b, a) for b, row in enumerate(man.get("schedule") or []) for a in row]
    mapped0 = next((D.mapped_sig(s) for b, a in first for s in (records.get(("sq1", a, b)) or {}).get("servers") or []
                    if "error" not in D.mapped_sig(s)), None)
    if mapped0 is None:
        problems.append(f"no {ALT} server records what it mapped, so the libraries in use are unchecked")
    attempts = []
    for (rnd, arm, b), res in records.items():
        servers = {s.get("instance"): s for s in res.get("servers") or []}
        why_srv = {k: server_problem(s, arm, man, want, mapped0) for k, s in servers.items()}
        for r in res.get("rows") or []:
            k = r.get("server_instance")
            why = (f"no record of its server instance {k}" if k not in servers else why_srv[k]) or \
                H.row_problem(r, meta)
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
    return {"man": man, "order": order, "meta": meta, "problems": problems + material, "material": material,
            "notes": notes, "attempts": attempts, "records": records, "builds": builds,
            "xids": D.kernel_xids(run_dir)}


def table(attempts: list[dict], rounds=ROUNDS) -> dict:
    """(arm, block, tag) -> the counted answered attempt, the first in round order."""
    return G.table(attempts, rounds)


def left_out(tab: dict) -> set:
    """Prompts for which a counted request generated fewer than 32 tokens or ended
    other than by length or stop: out of every comparison (the text part of the
    known negative reads them)."""
    return H.left_out(tab)


def baseline_named(attempts: list[dict]) -> list[dict]:
    """Attempts with either file's baseline under g_report's name, for its rules."""
    return [dict(a, arm=G.BASE) if a["arm"] in (OLD_BASE, NEW_BASE) else a for a in attempts]


def common_reason(attempts: list[dict]):
    return G.common_reason(baseline_named(attempts))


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
class Data(H.Data):
    """h_report's counted requests over Phase M's ten blocks."""

    def build(self, fn) -> tuple[dict, list[str]]:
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

    def did(self, new_arm: str, old_arm: str):
        """A difference in differences: per (prompt, block) with all four requests
        counted, the log ratio of `new_arm` to the new baseline less that of
        `old_arm` to the old baseline (a baseline as `new_arm` gives 0 less the old)."""
        def f(p, b):
            v = [self.lr(a, b, p) for a in (new_arm, NEW_BASE, old_arm, OLD_BASE)]
            return (v[0] - v[1]) - (v[2] - v[3]) if None not in v else None
        return self.build(f)


def estimate(vals: dict, level: float, gone, order: list[str]) -> dict:
    """g_report's estimator over prompts: four blocks a prompt, judged with at most
    ten of the prompts left out or short."""
    return G.estimate(vals, level, gone, min_blocks=MIN_BLOCKS, min_docs=len(order) - MAX_OUT, units=tuple(order))


def text_part(tab: dict, order: list[str]) -> dict:
    """The known negative's text part. Every prompt is read, one left out of the
    comparisons included; a prompt is judged with four blocks in which both
    baselines counted, and its two baselines differ when their texts differ in every
    such block. The part holds when no judged prompt's differ, and is judged with at
    most ten of the 100 prompts short of blocks. Differences in some blocks only are
    kept to be described."""
    differ, some, short, judged = [], {}, [], []
    for p in order:
        bs = [b for b in range(REPEATS) if (OLD_BASE, b, p) in tab and (NEW_BASE, b, p) in tab]
        if len(bs) < MIN_BLOCKS:
            short.append(p)
            continue
        judged.append(p)
        d = [b for b in bs if A.text(tab[(NEW_BASE, b, p)]["row"]) != A.text(tab[(OLD_BASE, b, p)]["row"])]
        if len(d) == len(bs):
            differ.append(p)
        elif d:
            some[p] = (len(d), len(bs))
    ok = len(short) <= MAX_OUT
    return {"judged": ok, "holds": ok and not differ, "differ": differ, "some": some, "short": short,
            "n_judged": len(judged)}


def known_negative(gd: Data, tab: dict, order: list[str]) -> dict:
    vals, gone = gd.d(NEW_BASE, OLD_BASE)
    return {"rate": H.known_negative_est(vals, gone, order), "text": text_part(tab, order)}


def kn_state(kn: dict) -> str:
    """'holds', 'rate fails' (the text part holds), 'text fails' or 'not judged'."""
    r, t = kn["rate"], kn["text"]
    if not (r["judged"] and t["judged"]):
        return "not judged"
    if not t["holds"]:
        return "text fails"
    return "holds" if r["lo"] >= KN_LO and r["hi"] <= KN_HI else "rate fails"


# ---- the guard ----------------------------------------------------------------------
def tokens_a_step(gd: Data, arm: str) -> list[float]:
    """Tokens a step of each counted request of a kept prompt, (n - 1) / (n - 1 - accepted)."""
    out = []
    for (a, b, p) in gd.tab:
        if a == arm and p not in gd.out:
            x = gd.tps(arm, b, p)
            if x is not None:
                out.append(math.exp(x))
    return out


def step_cost(gd: Data, arm: str, m: float | None) -> float | None:
    """An arm's step cost: its mean tokens a step over its counted requests of kept
    prompts over its point estimate against its own file's baseline (log `m`); an
    arm without speculation costs 1."""
    if D.is_baseline(arm):
        return 1.0
    t = tokens_a_step(gd, arm)
    if not t or m is None:
        return None
    return st.mean(t) / math.exp(m)


def remainder(c_old: float | None, c_new: float | None, k: float | None) -> float | None:
    """The planning script's r (analysis/m_predictions.py `remainder`): the larger of
    what the old file's pass and the new file's would keep of an offset k."""
    if c_old is None or c_new is None or k is None or k <= 0:
        return None
    return MP.remainder(c_old, c_new, k)


def head_verdict(est: dict, r: float, k: float) -> str:
    """The head's verdict with the guard on the remainder's side: with k below 1 it
    is shown faster only if its lower end less r is above 1, with k above 1 shown
    slower only if its upper end plus r is below 1; its other verdicts come from the
    interval as estimated."""
    lo = est["lo"] - (r if k < 1 else 0.0)
    hi = est["hi"] + (r if k > 1 else 0.0)
    return "faster" if lo > 0 else "slower" if hi < 0 else "not shown either way"


def shown_slower_old_side(est: dict, r: float) -> bool:
    """The two decisions' reading, the guard on the old file's side whatever k is:
    the interval's upper end less r below 1."""
    return est["hi"] - r < 0


# ---- the comparisons -----------------------------------------------------------------
def comparisons(gd: Data, tab: dict) -> dict:
    """Every registered comparison but the choice's and the switch's, which need the
    others' verdicts first, estimated; and what the guard reads."""
    o = gd.order
    out = {"kn": known_negative(gd, tab, o), "pos": {}, "old": {}, "head": {}, "claim": {}}
    for n in DEPTHS:
        vals, gone = gd.d(NEW[n], NEW_BASE)
        out["pos"][n] = {"family": "positive control", "label": f"{NEW[n]} against {NEW_BASE}", "arms": (NEW[n],),
                         "est": estimate(vals, PC_LEVEL, gone, o)}
    for n in HEAD_DEPTHS:
        vals, gone = gd.d(OLD[n], OLD_BASE)
        out["old"][n] = {"label": f"{OLD[n]} against {OLD_BASE}", "est": estimate(vals, PC_LEVEL, gone, o)}
    k = math.exp(out["kn"]["rate"]["m"]) if out["kn"]["rate"]["m"] is not None else None
    out["k"] = k
    out["cost"] = {}
    for n in HEAD_DEPTHS:
        out["cost"][OLD[n]] = step_cost(gd, OLD[n], out["old"][n]["est"]["m"])
    for n in DEPTHS:
        out["cost"][NEW[n]] = step_cost(gd, NEW[n], out["pos"][n]["est"]["m"])
    out["cost"][NEW_BASE] = out["cost"][OLD_BASE] = 1.0
    for n in HEAD_DEPTHS:
        vals, gone = gd.did(NEW[n], OLD[n])
        r = remainder(out["cost"][OLD[n]], out["cost"][NEW[n]], k)
        out["head"][n] = {"family": "head", "label": f"depth {n}", "arms": (NEW[n], OLD[n]),
                          "est": estimate(vals, HEAD_LEVEL, gone, o), "r": r, "k": k}
    for n in CLAIM_DEPTHS:
        vals, gone = gd.d(NEW[n], NEW[2])
        out["claim"][n] = {"family": "post's claim", "label": f"{NEW[n]} against {NEW[2]}", "arms": (NEW[n], NEW[2]),
                           "est": estimate(vals, CLAIM_LEVEL, gone, o)}
    return out


def why_not(c: dict, failing: set, gated: bool, kn: str | None = None) -> str | None:
    """Why a comparison gives no verdict: the run's gates, the known negative for the
    head and the switch, an arm failing the crash rule, or too few prompts."""
    if gated:
        return "no verdicts in this run"
    if kn is not None and kn in ("text fails", "not judged"):
        return f"the known negative's {'text part fails' if kn == 'text fails' else 'is not judged'}"
    bad = [a for a in c["arms"] if a in failing]
    if bad:
        return f"{', '.join(bad)} failing the crash rule"
    e = c["est"]
    if not e["judged"]:
        return (f"{len(e['docs'])} prompts kept ({len(e['gone'])} left out, {len(e['short'])} short of "
                f"{MIN_BLOCKS} blocks)")
    if c.get("family") in ("head", "switch") and c.get("r") is None:
        return "the guard's remainder cannot be computed (a step cost or the known negative's estimate is missing)"
    return None


def judge(cs: dict, failing: set, gated: bool) -> str:
    """Each comparison's verdict, or why it has none; returns the known negative's state."""
    kn = kn_state(cs["kn"])
    for n, c in cs["pos"].items():
        c["why"] = why_not(c, failing, gated)
        c["judged"] = c["why"] is None
        c["verdict"] = ("faster" if c["est"]["lo"] > 0 else "not shown faster") if c["judged"] else None
        c["eligible"] = c["judged"] and c["est"]["lo"] > WORTH_IT
    for n, c in cs["head"].items():
        c["why"] = why_not(c, failing, gated, kn)
        c["judged"] = c["why"] is None
        c["verdict"] = head_verdict(c["est"], c["r"], c["k"]) if c["judged"] else None
        # the move of the depth-1 settings reads the head at depth 1 alone, the guard on the old file's side
        c["blocks_move"] = shown_slower_old_side(c["est"], c["r"]) if c["judged"] and n == 1 else None
    for n, c in cs["claim"].items():
        c["why"] = why_not(c, failing, gated)
        c["judged"] = c["why"] is None
        e = c["est"]
        c["verdict"] = ("faster" if e["lo"] > 0 else "slower" if e["hi"] < 0 else "not shown either way") \
            if c["judged"] else None
    return kn


def choose(gd: Data, cs: dict, failing: set) -> dict:
    """Phase A's rule among the new file's depths: the reference is the judged depth
    with the highest estimate against the new baseline; another judged depth is near
    it unless its ratio to the reference has a one-sided upper bound below 0.98 at 95
    % Bonferroni over the other judged depths; the chosen depth is the smallest near
    one. A depth not judged, or failing the crash rule, takes no part; a nearness
    comparison not judged reads as near (not shown slower)."""
    judged = [n for n in DEPTHS if cs["pos"][n]["judged"]]
    out = {"judged": judged, "ref": None, "chosen": None, "near": {}, "vs": {}, "level": None}
    if not judged:
        return out
    ref = max(judged, key=lambda n: cs["pos"][n]["est"]["m"])
    others = [n for n in judged if n != ref]
    out["ref"] = ref
    if others:
        one = 1 - ALPHA / len(others)
        out["level"] = one
        for n in others:
            vals, gone = gd.d(NEW[n], NEW[ref])
            e = estimate(vals, G.one_sided(one), gone, gd.order)
            c = {"family": "choice", "label": f"{NEW[n]} against {NEW[ref]}", "arms": (NEW[n], NEW[ref]), "est": e}
            c["why"] = why_not(c, failing, False)
            c["judged"] = c["why"] is None
            c["verdict"] = (SHOWN_SLOWER if e["hi"] < NEAR_BEST else "near") if c["judged"] else None
            out["vs"][n] = c
            out["near"][n] = c["verdict"] != SHOWN_SLOWER
    out["near"][ref] = True
    out["chosen"] = min(n for n in judged if out["near"][n])
    return out


def setting_of(cs: dict, ch: dict) -> int | None:
    """Phase A's decision on the choice: the chosen depth if it is eligible, else the
    smallest near depth that is eligible, else no speculation (None)."""
    if ch["chosen"] is None:
        return None
    if cs["pos"][ch["chosen"]]["eligible"]:
        return ch["chosen"]
    near = [n for n in ch["judged"] if ch["near"].get(n) and cs["pos"][n]["eligible"]]
    return min(near) if near else None


def setting_arm(depth: int | None) -> str:
    return NEW_BASE if depth is None else NEW[depth]


def switch(gd: Data, cs: dict, depth: int | None, failing: set, gated: bool, kn: str) -> dict:
    """The switch: the new file's setting over the new baseline against Phase H's
    setting over the old baseline, a difference in differences at 95 %; the new file
    is shown slower when the interval's upper end less r is below 1, r with
    `spec-mtpe-n2-pr33778` as the old arm and the setting's as the new."""
    x = setting_arm(depth)
    vals, gone = gd.did(x, SWITCH_OLD)
    r = remainder(cs["cost"][SWITCH_OLD], cs["cost"].get(x), cs["k"])
    c = {"family": "switch", "label": f"{x} over {NEW_BASE} against {SWITCH_OLD} over {OLD_BASE}",
         "arms": (x, SWITCH_OLD), "est": estimate(vals, SWITCH_LEVEL, gone, gd.order), "r": r, "k": cs["k"]}
    c["why"] = why_not(c, failing, gated, kn)
    return switch_reading(c)


def switch_reading(c: dict) -> dict:
    """The switch's verdict, when it is judged: the guard on the old file's side whatever k is."""
    c["judged"] = c["why"] is None
    c["slower"] = shown_slower_old_side(c["est"], c["r"]) if c["judged"] else None
    c["verdict"] = ("the new file shown slower" if c["slower"] else "the new file not shown slower") \
        if c["judged"] else None
    return c


# ---- crashes ------------------------------------------------------------------------
def crash_rule(attempts: list[dict]) -> dict:
    """Per MTP arm: g_report's rule, its own (D and O) crashes against its own file's
    baseline's, weighted by the prompt tokens each sent over all its attempts."""
    out = {}
    for base, mtp in ((OLD_BASE, [OLD[n] for n in HEAD_DEPTHS]), (NEW_BASE, [NEW[n] for n in DEPTHS])):
        arms = [base, *mtp]
        tokens = {a: 0 for a in arms}
        own = {a: [] for a in arms}
        for x in attempts:
            if x["arm"] not in tokens:
                continue
            tokens[x["arm"]] += x["tokens"]
            if x["crash"] is not None and crash_counts_as(x["crash"], x["arm"]) in ("D", "O"):
                own[x["arm"]].append(x)
        kb, tb = len(own[base]), tokens[base]
        for arm in mtp:
            k, t = len(own[arm]), tokens[arm]
            p = G.GP.own_cause_p(k, t, kb, tb) if (k + kb == 0 or t + tb > 0) else None
            readable = sum(1 for x in own[arm] if x["crash"].get("kernel_log_read"))
            p_read = G.GP.own_cause_p(readable, t, kb, tb) if (readable + kb == 0 or t + tb > 0) else None
            failing = p is not None and p < G.CRASH_P
            out[arm] = {"own": k, "base": kb, "tokens": t, "base_tokens": tb, "against": base,
                        "share": t / (t + tb) if t + tb else None, "p": p, "failing": failing,
                        "unreadable": k - readable,
                        "rests_on_unreadable": failing and not (p_read is not None and p_read < G.CRASH_P)}
    return out


def crash_counts_as(c: dict, arm: str) -> str | None:
    """g_report's: an unreadable kernel log is O in an MTP arm and left out of a baseline's count."""
    return G.crash_counts_as(c, G.BASE if D.is_baseline(arm) else arm)


# ---- the decision -------------------------------------------------------------------
def name(depth: int | None) -> str:
    return NO_SPEC if depth is None else f"depth {depth}"


def decision(cs: dict, ch: dict | None, sw: dict | None, depth: int | None, failing: set, gated: bool,
             kn: str) -> dict:
    """The registered decision: the file and setting later phases use, the depth-1
    settings' file, and what the README says."""
    out = {"taken": False, "file": "old", "setting": None, "depth1": None, "readme": [], "why": ""}
    o1 = OLD[1] in failing
    if gated or kn in ("text fails", "not judged"):
        out["why"] = ("no verdicts in this run" if gated else
                      f"the known negative's {'text part fails' if kn == 'text fails' else 'is not judged'}, so the "
                      f"files are not shown to decode the main model alike")
        out["setting"] = None if SWITCH_OLD in failing else 2
        out["depth1"] = ("old", None if o1 else 1)
        out["readme"].append(
            f"Later phases keep the old file ({out['why']}), "
            + (f"without speculation until a registered rerun, since {SWITCH_OLD} fails the crash rule"
               if out["setting"] is None else "with Phase H's setting, the #33778 build at depth 2") + ".")
        out["readme"].append(depth1_line(out["depth1"], o1, "no decision was taken"))
        return out
    out["taken"] = True
    out["new_setting"] = depth
    x = setting_arm(depth)
    if x in failing:
        out["file"] = "old"
        out["setting"] = None if SWITCH_OLD in failing else 2
        out["readme"].append(
            "Later phases use the old file "
            + (f"without speculation until a registered rerun: {x} and {SWITCH_OLD} both fail the crash rule."
               if out["setting"] is None else f"at depth 2: the new file's setting, {x}, fails the crash rule."))
    elif SWITCH_OLD in failing:
        out["file"], out["setting"] = "new", depth
        out["readme"].append(f"Later phases use the new file with its setting, {name(depth)}: {SWITCH_OLD} fails "
                             f"the crash rule, so the switch is not read.")
    elif sw is not None and sw["judged"] and not sw["slower"]:
        out["file"], out["setting"] = "new", depth
        out["readme"].append(f"Later phases use the new file with its setting, {name(depth)}: the switch does not "
                             f"show it slower than the old file at depth 2.")
    else:
        out["file"], out["setting"] = "old", 2
        out["readme"].append(
            "Later phases use the old file at depth 2: the switch "
            + ("shows the new file's setting slower than it." if sw is not None and sw["judged"]
               else f"is not judged ({sw['why'] if sw is not None else 'not computed'})."))
    # the depth-1 settings
    h1 = cs["head"][1]
    move = (out["file"] == "new" and h1["judged"] and not h1["blocks_move"] and NEW[1] not in failing)
    if move:
        out["depth1"] = ("new", 1)
        out["readme"].append("Requests of 65,536 tokens or more, and phases with thinking off or requests in flight, "
                             "keep depth 1 and move to the new file: the head at depth 1 is judged and not shown "
                             "slower with the guard, and " + NEW[1] + " does not fail the crash rule.")
    else:
        out["depth1"] = ("old", None if o1 else 1)
        if out["file"] != "new":
            why = "later phases' setting is not on the new file"
        elif NEW[1] in failing:
            why = f"{NEW[1]} fails the crash rule"
        elif not h1["judged"]:
            why = f"the head at depth 1 is not judged ({h1['why']})"
        else:
            why = "the head at depth 1 is shown slower with the guard on the old file's side"
        out["readme"].append(depth1_line(out["depth1"], o1, why))
    return out


def depth1_line(d1: tuple, o1: bool, why: str) -> str:
    if d1[1] is None:
        return (f"Requests of 65,536 tokens or more, and phases with thinking off or requests in flight, run without "
                f"speculation until a registered rerun: they stay on the old file ({why}), and {OLD[1]} fails the "
                f"crash rule.")
    return (f"Requests of 65,536 tokens or more, and phases with thinking off or requests in flight, stay on the old "
            f"file at depth 1: {why}.")


def decision_lines(dec: dict, depth: int | None) -> list[str]:
    """The report's Decision section, line by line."""
    out = [f"- no decision ({dec['why']})" if not dec["taken"] else f"- Phase A's rule on the new file: {name(depth)}"]
    out.append(f"- later phases: the {dec['file']} file, {name(dec['setting'])}; the setting applies to one request "
               f"at a time, with thinking on, on prompts below 65,536 tokens, on the #33778 build")
    d1 = dec["depth1"]
    out.append(f"- the depth-1 settings: the {d1[0]} file, {name(d1[1])}")
    out += [f"- the README says: {line}" for line in dec["readme"]]
    out += [f"- next: {line}" for line in next_steps(dec)]
    out.append("- measured with the card at stock clocks (both offsets at 0)")
    return out


def next_steps(dec: dict) -> list[str]:
    """What the outcome changes next (Phase M, "What the outcome changes next")."""
    f = "the new file" if dec["file"] == "new" else "the old file"
    s = dec["setting"]
    out = [f"Phase I's registration is revised, before any Phase I data and in a commit of its own, to run on {f}"
           + (f"; its depth-2 arm becomes depth {s}" if s is not None and s >= 3 else "") + "."]
    out.append(f"Phases J and K use {f}.")
    out.append("Both files are kept on disk.")
    return out


# ---- unsloth's account --------------------------------------------------------------
def shares_by_arm(tab: dict, records: dict) -> dict:
    """{arm: (mean shares by position, requests read, requests not read with why)}:
    the unweighted mean over an arm's counted requests of each request's own
    `acc per pos` line."""
    per = {}
    for (rnd, arm, b), rec in records.items():
        if not D.is_mtp(arm):
            continue
        for (k, tag), v in request_acceptance(rec, arm).items():
            per[(rnd, arm, b, k, tag)] = v
    out = {}
    for arm in ARMS:
        if not D.is_mtp(arm):
            continue
        got, missing = [], []
        for a in tab.values():
            if a["arm"] != arm:
                continue
            shares, why = per.get((a["round"], arm, a["block"], a["instance"], a["tag"]), (None, "not read"))
            if shares is None:
                missing.append(f"{a['round']} rep{a['block']} {a['tag']}: {why}")
            else:
                got.append(shares)
        n = depth_of(arm)
        out[arm] = ([st.mean(x[i] for x in got) for i in range(n)] if got else None, len(got), missing)
    return out


def account(shares: dict) -> dict | None:
    """unsloth's account at depth 3, new against old: at position 1 it holds if the
    share moves by no more than 0.03 either way, at positions 2 and 3 if each rises
    by more than 0.03."""
    q_new, q_old = shares.get(NEW[STORY_DEPTH], (None,))[0], shares.get(OLD[STORY_DEPTH], (None,))[0]
    if q_new is None or q_old is None:
        return None
    # the shares are given to three decimals: the moves are compared at nine, so that a move of
    # exactly 0.03 reads as 0.03 whatever the floats' last bits
    d = [round(x - y, 9) for x, y in zip(q_new, q_old)]
    holds = [abs(d[0]) <= STORY_TOL] + [x > STORY_TOL for x in d[1:]]
    return {"moves": d, "holds": holds}


# ---- predictions --------------------------------------------------------------------
def predictions(cs: dict, ch: dict | None, sw: dict | None, failing: set, gated: bool, kn: str,
                material: list[str], texts: dict, acct: dict | None) -> list[tuple[str, str]]:
    """Each registered prediction scored: (statement, outcome). Prediction 2's old
    arms, prediction 4's texts and prediction 7 rest on figures outside the families
    and are not scored only when an arm they involve fails the crash rule or the run
    gives no verdicts; every other is not scored when a comparison it uses is not
    judged or gives no verdict, or involves an arm failing the crash rule. In a run
    without verdicts prediction 1 alone is scored, on the known negative's interval
    and texts, when it was judged and the run's prompt file, build and new file are
    the registered ones."""
    num = registered_numbers()
    out = []
    rate, text = cs["kn"]["rate"], cs["kn"]["text"]
    within = rate["judged"] and rate["lo"] >= KN_LO and rate["hi"] <= KN_HI
    name1 = "1. the known negative holds: its 90 % interval within 0.99 to 1.01, and no judged prompt's baselines differ in text"
    if not (rate["judged"] and text["judged"]):
        res1 = "not scored: the known negative is not judged"
    elif gated and material:
        res1 = "not scored: no verdicts in this run, and the run's prompt file, build or new file is not the registered one"
    else:
        res1 = "hit" if within and text["holds"] else "miss"
    if res1 in ("hit", "miss"):
        res1 += (f" ({G.ratio(rate['m'])}, {G.ratio(rate['lo'])} to {G.ratio(rate['hi'])}; {len(text['differ'])} "
                 f"prompts differing in text)")
    out.append((name1, res1))

    def scored(label, comps, test, arms=()):
        if gated:
            return label, "not scored: no verdicts in this run"
        if any(a in failing for c in comps for a in c["arms"]) or any(a in failing for a in arms):
            return label, "not scored: an arm failing the crash rule"
        if any(not c["judged"] for c in comps):
            return label, "not scored: " + "; ".join(sorted({c["why"] for c in comps if not c["judged"]}))
        return label, "hit" if test() else "miss"

    def outside(label, arms, test):
        if gated:
            return label, "not scored: no verdicts in this run"
        if any(a in failing for a in arms):
            return label, "not scored: an arm failing the crash rule"
        return label, test()

    pos = [cs["pos"][n] for n in HEAD_DEPTHS]
    out.append(scored("2. every new MTP arm at depths 1 to 3 faster than the new baseline and eligible", pos,
                      lambda: all(c["verdict"] == "faster" and c["eligible"] for c in pos)))
    r2 = num.get("2old")
    if r2 is None:
        out.append(("2. the old arms at depths 1 and 2 over the old baseline", "not scored: the registration's numbers not read"))
    else:
        def old_test():
            ms = [cs["old"][n]["est"]["m"] for n in (1, 2)]
            if None in ms:
                return "not scored: an old arm's estimate is missing"
            got = [D.round2(math.exp(m)) for m in ms]
            ok = all(g == D.round2(r2[OLD[n]]) for g, n in zip(got, (1, 2)))
            return ("hit" if ok else "miss") + f" ({got[0]}, {got[1]})"
        out.append(outside(f"2. the old arms at depths 1 and 2 round to {r2[OLD[1]]:.2f} and {r2[OLD[2]]:.2f} over "
                           f"the old baseline", (OLD[1], OLD[2]), old_test))
    r3 = num.get(3)
    if r3 is None:
        out.append(("3. ratios to the new baseline", "not scored: the registration's numbers not read"))
    else:
        label, res = scored("3. ratios to the new baseline, rounded to two decimals, in "
                            + ", ".join(f"depth {n} {MP.span(f'{r3[NEW[n]][0]:.2f}', f'{r3[NEW[n]][1]:.2f}')}"
                                        for n in HEAD_DEPTHS),
                            pos, lambda: all(D.rounds_within(math.exp(c["est"]["m"]), r3[NEW[n]])
                                             for n, c in zip(HEAD_DEPTHS, pos)))
        if res in ("hit", "miss"):
            res += " (" + ", ".join(f"depth {n} {D.round2(math.exp(c['est']['m']))}" for n, c in zip(HEAD_DEPTHS, pos)) + ")"
        out.append((label, res))
    r4 = num.get(4)
    heads = [cs["head"][n] for n in HEAD_DEPTHS]
    if r4 is None:
        out.append(("4. the head", "not scored: the registration's numbers not read"))
    else:
        label, res = scored("4. the head rounds to " + ", ".join(f"{r4[n][0]:.2f} to {r4[n][1]:.2f} at depth {n}"
                                                                 for n in HEAD_DEPTHS)
                            + ", and is shown faster at depths 2 and 3",
                            heads, lambda: all(D.rounds_within(math.exp(c["est"]["m"]), r4[n])
                                               for n, c in zip(HEAD_DEPTHS, heads))
                            and all(cs["head"][n]["verdict"] == "faster" for n in (2, 3)))
        if res in ("hit", "miss"):
            res += " (" + ", ".join(f"{D.round2(math.exp(c['est']['m']))} {c['verdict']}" for c in heads) + ")"
        out.append((label, res))

    def text_test():
        n = sum(texts[d]["differ"] for d in HEAD_DEPTHS)
        tot = sum(texts[d]["pairs"] for d in HEAD_DEPTHS)
        return ("hit" if n == 0 and tot > 0 else "miss") + f" ({n} of {tot} pairs differ)"
    out.append(outside("4. at each depth the two heads' texts are the same in every pair",
                       [a for n in HEAD_DEPTHS for a in (NEW[n], OLD[n])], text_test))
    want5 = num.get(5)
    label5 = f"5. Phase A's rule on the new head chooses depth {want5}"
    used = list(cs["pos"].values()) + (list(ch["vs"].values()) if ch else [])
    if want5 is None:
        out.append(("5. the choice", "not scored: the registration's statement not read"))
    else:
        label, res = scored(label5, used, lambda: ch is not None and ch["chosen"] == want5, arms=[NEW[n] for n in DEPTHS])
        if res in ("hit", "miss") and ch is not None:
            res += f" (depth {ch['chosen']}, reference depth {ch['ref']})"
        out.append((label, res))
    c3 = cs["claim"][3]
    if not num.get(6):
        out.append(("6. the post's claim", "not scored: the registration's statement not read"))
    else:
        label, res = scored("6. the post's claim fails: depth 3 is shown faster than depth 2", [c3],
                            lambda: c3["verdict"] == "faster")
        if res in ("hit", "miss"):
            res += f" ({G.ratio(c3['est']['m'])}, {c3['verdict']})"
        out.append((label, res))

    def story_test():
        if acct is None:
            return "not scored: the shares by position were not read for both depth-3 arms"
        ok = (not acct["holds"][0]) and acct["holds"][1] and acct["holds"][2]
        return ("hit" if ok else "miss") + " (" + ", ".join(f"{x:+.3f}" for x in acct["moves"]) + ")"
    if not num.get(7):
        out.append(("7. unsloth's account", "not scored: the registration's statement not read"))
    else:
        out.append(outside("7. unsloth's account at depth 3 fails at position 1 and holds at positions 2 and 3",
                           (NEW[STORY_DEPTH], OLD[STORY_DEPTH]), story_test))
    if not num.get(8):
        out.append(("8. the switch", "not scored: the registration's statement not read"))
    elif sw is None:
        out.append(("8. the switch does not show the new file slower",
                    "not scored: no verdicts in this run" if gated else "not scored: the switch is not read"))
    else:
        label, res = scored("8. the switch does not show the new file slower", [sw], lambda: not sw["slower"])
        out.append((label, res))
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
        why.append("env.txt records no passing control from a Phase M load pilot")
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
    b = data.get("builds")
    tree = b[ALT].get("tree") if b else None
    if not tree or not re.search(rf"^#33778 clone: \S+  HEAD [0-9a-f]{{40}}  tree {tree}  status: clean$", env, re.M):
        why.append("env.txt does not record the #33778 clone at the record's tree with no file modified")
        data["material"].append("the #33778 clone's tree is not recorded as the record's")
    rec = registered_record_sha()
    if not rec or not re.search(rf"^builds' record: {re.escape(HB.RECORD_REL)} sha256 {rec}; \d+ files of "
                                rf"{len(H.BUILDS)} builds, 0 differences$", env, re.M):
        why.append("env.txt does not record every file of both builds with its record's sha256")
        data["material"].append("the builds' files are not recorded as the record's")
    new = registered_new_file()
    if new is None or not re.search(rf"^new model file: {re.escape(new[0])} sha256 {new[1]} \({new[2]} bytes\)$",
                                    env, re.M) or not re.search(r"^model check: checked: 4 files, 3 distinct", env, re.M):
        why.append("env.txt does not record both model files hashed against their registered sha256")
        data["material"].append("the model files are not recorded as checked against the registration")
    if not (run_dir / "gpu_state_after.txt").exists():
        why.append("the clock-state check at the end of the run is not recorded")
    for f in ("OFFSETS_NOT_RESTORED", "STOPPED.txt"):
        if (run_dir / f).exists():
            why.append(f"the run has {f}")
    for f in sorted(run_dir.glob("*/HANG.json")) + sorted(run_dir.glob("*/DRIVER_GONE.json")):
        why.append(f"{f.parent.name} has {f.name}")
    return why


def ci(e: dict) -> str:
    return f"{G.ratio(e['lo'])} to {G.ratio(e['hi'])}" if e["m"] is not None else "-"


def row_of(c: dict, extra: str = "") -> str:
    e = c["est"]
    lvl = f"{100 * e['level']:.2f} %"
    word = c["verdict"] if c.get("judged") else f"not judged: {c.get('why')}"
    return (f"| {c['family']} | {c['label']} | {len(e['docs'])} | {e.get('blocks', '-')} | {G.ratio(e['m'])} | "
            f"{ci(e)} ({lvl}) | {D.fmt(e['df'], '.1f')} | {word}{extra} |")


def mean(xs):
    xs = [x for x in xs if x is not None]
    return st.mean(xs) if xs else None


def text_pairs(tab: dict, x: str, y: str) -> dict:
    """x against y in the same block: pairs, how many differ, their first differing
    characters, and the prompts whose texts were the same in every block."""
    pairs, differ, firsts, lens, by_p = 0, 0, [], [], {}
    for (a_, b, t), a in tab.items():
        if a_ != x or (y, b, t) not in tab:
            continue
        q = tab[(y, b, t)]["row"]
        pairs += 1
        d = A.first_divergence(A.text(a["row"]), A.text(q))
        by_p.setdefault(t, []).append(d == -1)
        if d != -1:
            differ += 1
            firsts.append(d)
        lens.append(a["row"]["predicted_n"] / q["predicted_n"])
    return {"pairs": pairs, "differ": differ, "firsts": firsts, "len": mean(lens),
            "same_every": [p for p, v in by_p.items() if all(v)]}


def self_agreement(tab: dict, arm: str) -> tuple[int, int]:
    """(prompts whose every counted request gave one text, prompts with two or more counted):
    a prompt counted in one block alone has nothing to agree with."""
    per: dict = {}
    for (a, b, t), x in tab.items():
        if a == arm:
            per.setdefault(t, []).append(A.text(x["row"]))
    many = [p for p, s in per.items() if len(s) >= 2]
    return sum(1 for p in many if len(set(per[p])) == 1), len(many)


def phase_h_session(gd: Data, order: list[str]) -> list[str]:
    """Described: each of Phase H's arms on the #33778 build against Phase H's run,
    another session (i_report's `session_diff`, a prompt term and each run's block
    term)."""
    try:
        import i_report as IR
        rows_h, out_h = IR.phase_h()
    except (SystemExit, OSError, ImportError) as e:
        return [f"- Phase H's arms against Phase H's run: Phase H's run cannot be read ({e})"]
    lines = []
    for arm in (OLD_BASE, OLD[1], OLD[2]):
        vals_m, gone_m = gd.build(lambda p, b, arm=arm: gd.lr(arm, b, p))
        vals_h = {(p, b): D.rate(r) for (a, b, p), r in rows_h.items() if a == arm}
        e = IR.session_diff(vals_m, gone_m, vals_h, out_h, order, 0.95)
        lines.append(f"- {arm} against Phase H's run of it: {G.ratio(e['m'])} ({ci(e)}, 95 %)")
    return lines


def described(run_dir: Path, data: dict, tab: dict, out: set, cs: dict, shares: dict, texts: dict,
              failing: set, gated: bool, sw: dict | None, ch: dict | None = None) -> None:
    """Phase M's "Described, not judged"."""
    gd = Data(tab, out, data["order"])
    print("\n## Described, not judged")
    for arm in ARMS:
        if not D.is_mtp(arm):
            continue
        q, n, missing = shares[arm]
        tps = tokens_a_step(gd, arm)
        print(f"- {arm}: acceptance by draft position "
              + (", ".join(f"position {i + 1} {GM.fmt(c)}" for i, c in enumerate(q)) if q
                 else "not read from any request's line") + f" over {n} requests"
              + (f" ({len(missing)} not read, first: {missing[0]})" if missing else "")
              + f"; tokens a step {GM.fmt(st.mean(tps) if tps else None)}, step cost {GM.fmt(cs['cost'].get(arm))}")
    for n in HEAD_DEPTHS:
        e = cs["old"][n]["est"]
        print(f"- {OLD[n]} against {OLD_BASE}: {G.ratio(e['m'])} ({ci(e)}, {100 * e['level']:.2f} %)")
    for line in phase_h_session(gd, data["order"]):
        print(line)
    kr = cs["kn"]["rate"]
    print(f"- the known negative's offset, k = {GM.fmt(cs['k'], '.4f')} ({ci(kr)}, 90 %)")
    for n in HEAD_DEPTHS:
        h = cs["head"][n]
        e = h["est"]
        vals, gone = gd.d(NEW[n], OLD[n])
        ea = estimate(vals, HEAD_LEVEL, gone, data["order"])
        vals, gone = gd.tokens(NEW[n], OLD[n])
        et = estimate(vals, HEAD_LEVEL, gone, data["order"])
        print(f"- the head at depth {n}: as estimated {G.ratio(e['m'])} ({ci(e)}), r {GM.fmt(h['r'], '.4f')}; arm "
              f"against arm {G.ratio(ea['m'])} ({ci(ea)}); tokens a step, {NEW[n]} against {OLD[n]}, "
              f"{G.ratio(et['m'])} ({ci(et)})")
    if sw is not None:
        vals, gone = gd.d(sw["arms"][0], SWITCH_OLD)
        ea = estimate(vals, SWITCH_LEVEL, gone, data["order"])
        print(f"- the switch: as estimated {G.ratio(sw['est']['m'])} ({ci(sw['est'])}), r {GM.fmt(sw['r'], '.4f')}; "
              f"arm against arm, {sw['arms'][0]} against {SWITCH_OLD}, {G.ratio(ea['m'])} ({ci(ea)})")
    for n in HEAD_DEPTHS:
        t = texts[n]
        same = set(t["same_every"]) - out
        vals, gone = gd.did(NEW[n], OLD[n])
        e = estimate({k: v for k, v in vals.items() if k[0] in same}, HEAD_LEVEL,
                     gone + [p for p in data["order"] if p not in same and p not in gone], data["order"])
        print(f"- texts at depth {n}, {NEW[n]} against {OLD[n]}: {t['differ']} of {t['pairs']} pairs differ"
              + (f", first differing characters {sorted(t['firsts'])[:20]}" if t["firsts"] else "")
              + f"; length ratio {GM.fmt(t['len'])}; the head over the {len(same)} prompts whose texts were the same "
              f"in every block {G.ratio(e['m'])}")
    kt = cs["kn"]["text"]
    print(f"- the baselines' texts: {kt['n_judged']} prompts judged, {len(kt['short'])} short of {MIN_BLOCKS} blocks, "
          f"{len(kt['differ'])} differing in every block"
          + (f" ({', '.join(kt['differ'])})" if kt["differ"] else "")
          + "; differing in some blocks only: "
          + (", ".join(f"{p} {a} of {b}" for p, (a, b) in kt["some"].items()) if kt["some"] else "none"))
    for arm in (OLD_BASE, NEW_BASE):
        a, b = self_agreement(tab, arm)
        print(f"- {arm} against itself across blocks: one text in every counted block for {a} of the {b} prompts "
              f"counted in two blocks or more")
    for x in [a for a in ARMS if D.is_mtp(a)]:
        t = text_pairs(tab, x, NEW_BASE if is_new(x) else OLD_BASE)
        print(f"- {x} against its file's baseline: {t['differ']} of {t['pairs']} pairs differ in text; length ratio "
              f"{GM.fmt(t['len'])}")
    kinds = sorted({m["kind"] for m in data["meta"].values() if m.get("kind")})
    fams = [(c["family"], c["label"], v) for c, v in comparison_values(gd, cs, ch, sw)]
    print("- every comparison by kind (the mean of its per-request values over the kind's prompts):")
    for kd in kinds:
        parts = []
        for fam, label, vals in fams:
            v = [x for (p, _), x in vals.items() if data["meta"][p]["kind"] == kd]
            parts.append(f"{fam} {label} {G.ratio(st.mean(v)) if v else '-'}")
        print(f"  - {kd}: " + "; ".join(parts))
    full = {a["tag"] for a in tab.values() if a["row"]["predicted_n"] != MAX_TOKENS}
    for label, (t2, o2) in {f"over only the prompts whose every request reached {MAX_TOKENS} tokens": (tab, out | full),
                            "without requests answered in a retry round":
                                ({k: a for k, a in tab.items() if a["round"] == "sq1"}, out)}.items():
        other = comparisons(Data(t2, o2, data["order"]), t2)
        judge(other, failing, gated)
        print(f"- {label}: {len(t2)} requests, {len(o2)} prompts left out; "
              + "; ".join(f"{c['family']} {c['label']} {G.ratio(c['est']['m'])} {c['verdict'] or 'not judged'}"
                          for c in [*other["pos"].values(), *other["head"].values(), *other["claim"].values()]))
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


def comparison_values(gd: Data, cs: dict, ch: dict | None = None, sw: dict | None = None) -> list[tuple[dict, dict]]:
    """(comparison, its per (prompt, block) values) for every comparison of the families: the known
    negative's rate part, the positive control, the head, the choice's, the post's claim and the switch."""
    kn = {"family": "known negative", "label": f"{NEW_BASE} against {OLD_BASE}"}
    out = [(kn, gd.d(NEW_BASE, OLD_BASE)[0])]
    out += [(c, gd.d(NEW[n], NEW_BASE)[0]) for n, c in cs["pos"].items()]
    out += [(c, gd.did(NEW[n], OLD[n])[0]) for n, c in cs["head"].items()]
    out += [(c, gd.d(*c["arms"])[0]) for c in (ch or {}).get("vs", {}).values()]
    out += [(c, gd.d(NEW[n], NEW[2])[0]) for n, c in cs["claim"].items()]
    if sw is not None:
        out.append((sw, gd.did(sw["arms"][0], SWITCH_OLD)[0]))
    return out


def reading(run_dir: Path, data: dict) -> int:
    attempts = data["attempts"]
    tab = table(attempts)
    out = left_out(tab)
    gd = Data(tab, out, data["order"])
    why = gates(run_dir, data)
    print(f"# Phase M, {run_dir.name}: {len(tab)} of {REPEATS * len(ARMS) * len(data['order'])} requests counted")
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
          "file's baseline)")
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
    cs = comparisons(gd, tab)
    kn = judge(cs, failing, gated)
    ch = None if gated else choose(gd, cs, failing)
    depth = setting_of(cs, ch) if ch is not None else None
    withheld = gated or kn in ("text fails", "not judged")
    sw = None
    if not withheld and setting_arm(depth) not in failing and SWITCH_OLD not in failing:
        sw = switch(gd, cs, depth, failing, gated, kn)
    if why:
        print("\nNo verdicts: " + "; ".join(why) + ".")
    print("\n## The families")
    kr, kt = cs["kn"]["rate"], cs["kn"]["text"]
    print(f"- the known negative, {NEW_BASE} against {OLD_BASE}: rate {G.ratio(kr['m'])} ({ci(kr)}, 90 %, "
          f"{len(kr['docs'])} prompts, blocks only), "
          + (("within 0.99 to 1.01" if kr["lo"] >= KN_LO and kr["hi"] <= KN_HI else "not within 0.99 to 1.01")
             if kr["judged"] else "not judged")
          + f"; text {('holds' if kt['holds'] else 'fails') if kt['judged'] else 'not judged'} "
          f"({kt['n_judged']} prompts judged, {len(kt['differ'])} differing in every block); {kn}")
    print("\n| family | comparison | prompts | blocks | ratio | interval | df | verdict |")
    print("|---|---|---|---|---|---|---|---|")
    for c in cs["pos"].values():
        print(row_of(c, "; eligible" if c.get("eligible") else ""))
    for c in cs["head"].values():
        print(row_of(c, f"; r {GM.fmt(c['r'], '.4f')}, k {GM.fmt(c['k'], '.4f')}"
                        + ("; blocks the depth-1 move" if c.get("blocks_move") else "")))
    for c in (ch or {}).get("vs", {}).values():
        print(row_of(c))
    for c in cs["claim"].values():
        print(row_of(c))
    if sw is not None:
        print(row_of(sw, f"; r {GM.fmt(sw['r'], '.4f')}"))
    if not gated and kn in ("text fails", "not judged"):
        print(f"\nThe known negative's {'text part fails' if kn == 'text fails' else 'is not judged'}: the files are "
              f"not shown to decode the main model alike, so the head and the switch give no verdicts and no decision "
              f"is taken; the comparisons within the new file are judged.")
    elif not gated and kn == "rate fails":
        print(f"\nThe known negative's rate part fails alone: nothing is withheld; the offset, k = "
              f"{GM.fmt(cs['k'], '.4f')}, is reported and the guard reads it.")
    if ch is not None:
        print("\n### The choice")
        if ch["ref"] is None:
            print("- no new depth is judged: no depth is chosen")
        else:
            print(f"- the reference: depth {ch['ref']}; near it: "
                  + ", ".join(f"depth {n}" for n in ch["judged"] if ch["near"].get(n))
                  + f"; chosen: depth {ch['chosen']}; "
                  + (f"the new file's setting: {name(depth)}" if not withheld else
                     "no decision is taken (the known negative's text part fails or it is not judged), so the "
                     "new file has no setting"))
            for n, c in ch["vs"].items():
                if not c["judged"]:
                    print(f"- depth {n} against the reference is not judged ({c['why']}): it reads as near, since "
                          f"Phase A's rule counts a depth near unless it is shown more than 2 % slower")
    claim = "not judged: no verdicts in this run" if gated else claim_state(cs)
    print(f"\n### The post's claim: {claim}")
    shares = shares_by_arm(tab, data["records"])
    acct = account(shares)
    print("\n### unsloth's account at depth 3 (each request's own `acc per pos` line)")
    if acct is None:
        print("- not read: the shares by position were not read for both depth-3 arms")
    else:
        print("- new against old: " + ", ".join(
            f"position {i + 1} {x:+.3f} ({'holds' if h else 'does not hold'})"
            for i, (x, h) in enumerate(zip(acct["moves"], acct["holds"]))))

    print("\n## Decision")
    dec = decision(cs, ch, sw, depth, failing, gated, kn)
    for line in decision_lines(dec, depth):
        print(line)

    texts = {n: text_pairs(tab, NEW[n], OLD[n]) for n in HEAD_DEPTHS}
    print("\n## Predictions")
    for label, res in predictions(cs, ch, sw, failing, gated, kn, data["material"], texts, acct):
        print(f"- {label}: {res}")
    described(run_dir, data, tab, out, cs, shares, texts, failing, gated, sw, ch)
    return 1 if gated else 0


def claim_state(cs: dict) -> str:
    """The post's claim: it holds when depth 2 has the highest estimate of the five new
    depths and depths 3, 4 and 5 are all shown slower than it; it fails when any of
    them is shown faster; otherwise it is not settled."""
    cl = [cs["claim"][n] for n in CLAIM_DEPTHS]
    if any(c["judged"] and c["verdict"] == "faster" for c in cl):
        return "fails (" + ", ".join(f"depth {n} {c['verdict'] or 'not judged'}" for n, c in zip(CLAIM_DEPTHS, cl)) + ")"
    ms = [cs["pos"][n]["est"]["m"] for n in DEPTHS]
    top = None not in ms and max(DEPTHS, key=lambda n: cs["pos"][n]["est"]["m"]) == 2
    if top and all(c["judged"] and c["verdict"] == "slower" for c in cl):
        return "holds (depth 2 the highest estimate, depths 3, 4 and 5 shown slower)"
    return "not settled (" + ", ".join(f"depth {n} {c['verdict'] or 'not judged'}" for n, c in zip(CLAIM_DEPTHS, cl)) \
        + f"; depth 2 {'is' if top else 'is not'} the highest estimate)"


def main(argv: list[str]) -> int:
    if argv[:1] == ["--retries"]:
        if len(argv) != 3 or argv[1] not in ("1", "2"):
            print("usage: m_report.py --retries 1|2 RUN_DIR", file=sys.stderr)
            return 2
        try:
            for arm, b, tags in retries(Path(argv[2]), int(argv[1])):
                print(f"{arm} {b} {','.join(tags)}")
        except SystemExit as e:
            print(e, file=sys.stderr)
            return 1
        return 0
    if len(argv) != 1:
        print("usage: m_report.py RUN_DIR | --retries 1|2 RUN_DIR", file=sys.stderr)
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
