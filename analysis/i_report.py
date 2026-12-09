"""Phase I's reading, as PREREGISTRATION.md fixes it (Phase I, "Windows" to
"Predictions"; bench/I_HARNESS.md, item 18).

    python3 analysis/i_report.py results/i1_<stamp>
    python3 analysis/i_report.py --retries N results/i1_<stamp>
        the requests bench/run_d.sh sends again in retry round N (1 after the
        square, 2 after the first round): one line per arm-run, `ARM BLOCK
        TAG,TAG,...`, the arm-run's requests with no counted attempt so far, in
        the prompt file's order. An arm-run whose round-N directory exists has
        run that round and is not listed again.

One 4 x 4 Williams square on the #33778 build: `baseline-pr33778`,
`spec-mtpe-n1-pr33778` and `spec-mtpe-n2-pr33778`, whose requests are streamed,
and `spec-mtpe-n2-pr33778-nostream`, the depth-2 server with its requests not
streamed. Each arm-run sends Phase H's 100 prompts at up to 2,048 tokens.

A request counts as in Phase H (analysis/h_report.py's server and row checks)
and, when streamed, only if its stream was read to `data: [DONE]` with no
breach of the registration's "Rules" (bench/i_stream.py), its final timings the
row's. The whole-response rate is the final timings' `predicted_n /
predicted_ms`; the windows are placed again here from the steps the runner
recorded, by bench/i_stream.py. The estimator is analysis/g_report.py's with
prompts as the units: three of the four blocks a prompt, at most ten of the 100
prompts and five of the long set's 51 left out or short, and a window
comparison judged with at least 20 prompts. A prompt is left out of every
comparison when a counted request for it has fewer than 32 tokens or ends other
than by length or stop.

The long set is computed from Phase H's run (results/h1_20261209_021336) as
analysis/i_predictions.py computes it, and must be the list
analysis/i_predictions_output.md prints. Families, Bonferroni within each: the
known negative (`spec-mtpe-n2-pr33778` against its non-streamed twin, blocks
only, 90 %, within 0.99 to 1.01); the positive control (97.5 %, eligible above
1.01); question 1 (depth 1 against depth 2 over the 100 prompts and over the
long set, two-sided 90 %, upper bound against 0.98, both needed); question 2
(depths 1 and 2 at windows 2 and 3, 98.75 %); question 3 (window 1: Phase H's
three verdicts at Phase H's levels, and the difference from Phase H's six
blocks, 97.5 %). Without the known negative holding, no verdict but its own.
Each MTP arm's crash rule is analysis/g_report.py's against the baseline; a
comparison with an arm that fails it is not judged.

The report never stops on a run it cannot judge: it prints "No verdicts: ..."
with the reasons, and exits 1.
"""
from __future__ import annotations

import hashlib
import importlib.util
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
import h_report as H  # noqa: E402


def _bench(name: str):
    spec = importlib.util.spec_from_file_location(f"i_report_{name}", ROOT / "bench" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


IS = _bench("i_stream")
HB = H.HB

RUN = "i1"
SEED = D.RUNS[RUN]["seed"]
ARMS = tuple(D.RUNS[RUN]["arms"])
REPEATS = D.RUNS[RUN]["repeats"]
ALT = H.ALT
BASE = H.BASE[ALT]
N1, N2 = H.MTP[ALT]
NOSTREAM = f"{N2}{D.NOSTREAM_SUFFIX}"
assert ARMS == (BASE, N1, N2, NOSTREAM)
MTP = (N1, N2, NOSTREAM)
STREAMED = (BASE, N1, N2)
DEPTH = {BASE: 0, N1: 1, N2: 2, NOSTREAM: 2}
PROMPT_REL = H.PROMPT_REL
PROMPT_FILE = H.PROMPT_FILE
ROUNDS = G.ROUNDS
MIN_TOKENS = A.MIN_TOKENS            # a request counts with at least 32 tokens, ended by length or stop
MAX_TOKENS = 2048
MIN_BLOCKS = 3                       # of four, for a prompt kept in a comparison
MAX_OUT = 10                         # prompts a judged comparison over the 100 may lose
MAX_OUT_LONG = 5                     # of the long set's
MIN_WINDOW = 20                      # prompts a window comparison needs
ALPHA = 0.05
KN_LEVEL = 0.90                      # the known negative: Phase A's noise floor, blocks only
KN_LO, KN_HI = H.KN_LO, H.KN_HI
POS_LEVEL = 1 - ALPHA / 2            # two MTP arms against the baseline
CHOICE_LEVEL = 0.90                  # two-sided: Phase A's one-sided 95 % bounds with two depths
Q2_LEVEL = 1 - ALPHA / 4             # two depths x two later windows
Q3_LEVEL = 1 - ALPHA / 2             # two ratios against Phase H
H_POS_LEVEL = H.POS_LEVEL            # Phase H's levels, for its verdicts: 98.75 %
H_CHOICE_LEVEL = H.CHOICE_LEVEL      # two-sided 95 %, one-sided 97.5 %
WORTH_IT = A.WORTH_IT                # log 1.01: eligibility
NEAR_BEST = A.NEAR_BEST              # log 0.98: the choice
COLLAPSE = D.COLLAPSE
CPUS = G.CPUS
CLIENT_CPUS = [8, 9, 10]
RUN_H = "results/h1_20261209_021336"
LONG_LIST = "analysis/i_predictions_output.md"
WINDOW_LAST = dict(IS.WINDOWS)
SHOWN = "depth 1 more than 2 % slower"
# what every request adds to Phase H's body ("Requests")
REQUEST_BODY = {"streamed": {"stream": True, "stream_options": {"include_usage": True}, "timings_per_token": True},
                "not_streamed": {"stream": False, "timings_per_token": True}}


# ---- the registration ---------------------------------------------------------------
def phase_i_section(text: str) -> str:
    """Phase I's section: from its `## Phase I:` heading to the next `## ` heading,
    its `### ` addenda included, as bench/run_d.sh cuts it; "" when there is none."""
    m = re.search(r"^## Phase I:.*?(?=^## |\Z)", text, re.M | re.S)
    return m.group(0) if m else ""


def section() -> str:
    """Phase I's section, its lines joined, as bench/run_d.sh joins them."""
    return HB.joined(phase_i_section(D.read_text(ROOT / "PREREGISTRATION.md") or ""))


def registered_prompt_sha() -> str | None:
    got = re.findall(r"`bench/prompts/h_prompts\.jsonl`, sha256 `([0-9a-f]{64})`", section())
    return got[0] if len(got) == 1 else None


def registered_record_sha() -> str | None:
    got = HB.REGISTERED.findall(section())
    return got[0] if len(got) == 1 else None


def registered_limit() -> int | None:
    """The hang's limit as bench/run_d.sh reads it from Phase I's section."""
    reg = section()
    lines = re.findall(r"`BENCH_REQUEST_LIMITS=all:([0-9]+)`", reg)
    if reg.count("BENCH_REQUEST_LIMITS") != len(lines):
        return None
    if lines:
        return int(lines[-1])
    said = re.findall(r"A request unanswered within ([0-9]+) s while its server lives is a hang", reg)
    return int(said[0]) if len(said) == 1 else None


def registered_ranges() -> dict:
    """Predictions 3, 5 and 6's numbers, read from the registration's text."""
    reg = section()
    out = {}
    m = re.search(r"depth 1 over the baseline ([0-9.]+) to ([0-9.]+), depth 2 over the baseline ([0-9.]+) to "
                  r"([0-9.]+), depth 1 over depth 2 ([0-9.]+) to ([0-9.]+) over the 100 prompts and ([0-9.]+) to "
                  r"([0-9.]+) over the long set", reg)
    if m:
        v = [float(x) for x in m.groups()]
        out[3] = {"pos " + N1: (v[0], v[1]), "pos " + N2: (v[2], v[3]), "all": (v[4], v[5]), "long": (v[6], v[7])}
    m = re.search(r"MTP's gain in windows 2 and 3 over window 1 rounds to ([0-9.]+) to ([0-9.]+) at each depth", reg)
    if m:
        out[5] = (float(m.group(1)), float(m.group(2)))
    m = re.search(rf"On window 1, `{N2}` over `{BASE}` rounds to ([0-9.]+) and `{N1}` over `{N2}` to ([0-9.]+)", reg)
    if m:
        out[6] = (float(m.group(1)), float(m.group(2)))
    return out


def read_builds() -> tuple[dict | None, str | None]:
    sha = registered_record_sha()
    if sha is None:
        return None, "Phase I's section gives the builds' record's sha256 other than once"
    try:
        return HB.read_record(sha, ROOT), None
    except HB.RecordError as e:
        return None, f"bench/h_builds.py refuses the builds' record: {e}"


# ---- Phase H's run and the long set ------------------------------------------------
_PHASE_H: dict = {}


def phase_h() -> tuple[dict, set]:
    """Phase H's counted rows {(arm, block, tag): row} and its prompts left out, read once."""
    if "rows" not in _PHASE_H:
        data = H.load(ROOT / RUN_H)
        tab = H.table(data["attempts"])
        _PHASE_H["rows"] = {k: a["row"] for k, a in tab.items()}
        _PHASE_H["out"] = H.left_out(tab)
    return _PHASE_H["rows"], _PHASE_H["out"]


def listed_long_set() -> list[str] | None:
    """The long set as analysis/i_predictions_output.md lists it."""
    text = D.read_text(ROOT / LONG_LIST) or ""
    m = re.search(r"^Its prompts, in the prompt file's order: (.*)\.$", text, re.M)
    return re.findall(r"`([^`]+)`", m.group(1)) if m else None


def long_set(order: list[str]) -> tuple[list[str], str | None]:
    """The prompts at which Phase H's three #33778 arms reached its 512-token cap in
    every block, in the file's order, and why it cannot be used, or None."""
    rows, _ = phase_h()
    got = [t for t in order
           if all((rows.get((a, b, t)) or {}).get("predicted_n") == H.MAX_TOKENS
                  for a in (BASE, N1, N2) for b in range(H.REPEATS))]
    listed = listed_long_set()
    if listed is None:
        return got, f"{LONG_LIST} lists no long set"
    if got != listed:
        return got, (f"the long set computed from {RUN_H} ({len(got)} prompts) is not the {len(listed)} "
                     f"{LONG_LIST} lists")
    return got, None


# ---- one request ---------------------------------------------------------------------
def row_problem(row: dict, arm: str, meta: dict) -> str | None:
    """Why an answered request does not count, its server aside, or None: Phase H's
    checks, and a streamed request's stream (registration, Phase I, "Rules")."""
    why = H.row_problem(row, meta)
    if why:
        return why
    if arm == NOSTREAM:
        if row.get("streamed") is not False or "stream" in row:
            return "a request of the non-streamed arm that was streamed"
        return None
    s = row.get("stream")
    if row.get("streamed") is not True or not isinstance(s, dict):
        return "a request of a streamed arm that was not streamed"
    if not s.get("answered"):
        return f"its stream was not answered ({s.get('error')})"
    if s.get("problems"):
        return f"its stream breaks the registration's rules: {s['problems'][0]}"
    final = (s.get("closing") or {}).get("timings")
    if row.get("timings") != final:
        return "its final timings are not its stream's"
    steps = s.get("steps")
    if not (isinstance(steps, list) and steps and isinstance(final, dict)
            and steps[-1][:2] == [final.get("predicted_n"), final.get("predicted_ms")]):
        return "its steps do not end at its final timings"
    return None


# ---- the run -------------------------------------------------------------------------
def manifest_problems(man: dict, where: str, order: list[str], arms: list[str], limit: int | None,
                      square: bool, block: int | None = None) -> list[str]:
    """Every field of a manifest that differs from the registered run, the prompt
    file and the build aside (h_report's `material_problems`)."""
    want = {k: v for k, v in A.MANIFEST.items() if k not in ("prompt_set_sha256", "n_prompts", "prompt_set")}
    sb = man.get("server_bin") if isinstance(man.get("server_bin"), dict) else {}
    want.update({"prompt_set": "h100", "ctx": str(D.CTX), "common_args": list(A.COMMON), "hardcap_suffix": None,
                 "arms": {a: D.flags_of(a) for a in arms}, "arm_concurrency": {a: 1 for a in arms},
                 "arm_ctx": {a: str(D.CTX) for a in arms}, "load_pilot": False, "port": D.PORT, "kv": "q8_0",
                 "resume": True, "graph_debug": False, "pilot_set": None, "registered_tags": order,
                 "prompt_file": PROMPT_REL, "bin_suffix": f"-{ALT}", "arm_build": {a: ALT for a in arms},
                 "arm_server_bin": {a: sb.get(ALT) for a in arms},
                 "request_limits": {"all": limit} if limit is not None else "a registered limit",
                 "max_tokens": MAX_TOKENS, "stream": True, "nostream_suffix": D.NOSTREAM_SUFFIX,
                 "arm_streamed": {a: a != NOSTREAM for a in arms}, "request_body": REQUEST_BODY,
                 "client_cpus": CLIENT_CPUS})
    if square:
        want.update({"schedule_seed": SEED, "order_mode": "williams", "repeats": REPEATS, "only_tags": None,
                     "block": None, "n_prompts": len(order)})
    else:
        want.update({"order_mode": "cyclic", "repeats": 1, "block": block})
    out = [f"{where} manifest {k} is {man.get(k)!r}, the registration {v!r}" for k, v in want.items()
           if man.get(k) != v]
    if set(sb) != set(H.BUILDS):
        out.append(f"{where} manifest server_bin is {man.get('server_bin')!r}, not one binary for each of {H.BUILDS}")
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
    problems, material, notes = [], [], []
    man = D.read_json(run_dir / "sq1" / "manifest.json")
    if not isinstance(man, dict):
        raise SystemExit(f"{run_dir}/sq1/manifest.json is missing or not JSON")
    order, meta = H.prompt_meta()
    reg_prompt, reg_record = registered_prompt_sha(), registered_record_sha()
    if reg_prompt is None:
        material.append("Phase I's section gives the prompt file's sha256 other than once")
    if hashlib.sha256(PROMPT_FILE.read_bytes()).hexdigest() != reg_prompt:
        material.append(f"{PROMPT_REL} in this tree is not the registered file")
    builds, why = read_builds()
    want = H.expected(builds) if builds is not None else None
    tree = builds[ALT].get("tree") if builds is not None else None
    if builds is None:
        material.append(why)
    limit = registered_limit()
    if limit is None:
        problems.append("Phase I's section gives no single request limit")
    problems += manifest_problems(man, "sq1", order, list(ARMS), limit, square=True)
    material += H.material_problems(man, "sq1", want, tree, reg_prompt, reg_record)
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
    # the first #33778 server's mapped objects, the reference for every server
    first = [(b, a) for b, row in enumerate(man.get("schedule") or []) for a in row]
    mapped0 = next((D.mapped_sig(s) for b, a in first for s in (records.get(("sq1", a, b)) or {}).get("servers") or []
                    if "error" not in D.mapped_sig(s)), None)
    if mapped0 is None:
        problems.append(f"no {ALT} server records what it mapped, so the libraries in use are unchecked")
    attempts = []
    for (rnd, arm, b), res in records.items():
        servers = {s.get("instance"): s for s in res.get("servers") or []}
        why_srv = {k: H.server_problem(s, arm, man, want, mapped0) for k, s in servers.items()}
        for r in res.get("rows") or []:
            k = r.get("server_instance")
            why = (f"no record of its server instance {k}" if k not in servers else why_srv[k]) \
                or row_problem(r, arm, meta)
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
    fill_rows(attempts, notes)
    sent_once(attempts, notes)
    try:
        long, lwhy = long_set(order)
    except SystemExit as e:
        long, lwhy = None, f"Phase H's run cannot be read: {e}"
    if lwhy:
        problems.append(lwhy)
    return {"man": man, "order": order, "meta": meta, "problems": problems + material, "material": material,
            "notes": notes, "attempts": attempts, "records": records, "builds": builds, "long": long,
            "xids": D.kernel_xids(run_dir)}


def sending(a: dict) -> tuple:
    """The one sending an attempt records: round, arm, block, tag, attempt and server instance."""
    return a["round"], a["arm"], a["block"], a["tag"], a["attempt"], a["instance"]


def counted_tokens(row: dict):
    """The prompt tokens a row's own response or log part gives, or None (Phase H's order)."""
    for x in ((row.get("usage") or {}).get("prompt_tokens"), row.get("usage_prompt_tokens"),
              (row.get("timings") or {}).get("prompt_n"), row.get("prompt_n"), row.get("log_n_tokens")):
        if isinstance(x, int):
            return x
    return None


def fill_rows(attempts: list[dict], notes: list[str]) -> None:
    """A row that does not count and gives no prompt tokens of its own (a request answered with
    an HTTP error before its part of the log) was still one sending: it weighs what Phase H gives
    a crashed attempt of unknown count, the count of an answered request of the same prompt and
    arm, else the one other arms' answered requests give, else none."""
    same: dict = {}
    other: dict = {}
    for a in attempts:
        if a["answered"]:
            n = counted_tokens(a["row"])
            if n is not None:
                same.setdefault((a["arm"], a["tag"]), n)
                other.setdefault(a["tag"], []).append(n)
    for a in attempts:
        if not a["answered"] or counted_tokens(a["row"]) is not None:
            continue
        n = same.get((a["arm"], a["tag"]))
        if n is None and other.get(a["tag"]):
            n = Counter(other[a["tag"]]).most_common(1)[0][0]
        if n is not None:
            a["tokens"] = n
            where = f"{a['round']} {a['arm']} rep{a['block']} {a['tag']} attempt {a['attempt']}"
            # Phase H's note that it weighs none (h_report.attempt_tokens) no longer holds: one sentence
            weighs_none = f"{where}: its response gives no prompt tokens, so it weighs none in the crash rule"
            notes[:] = [x for x in notes if x != weighs_none]
            notes.append(f"{where}: its row gives no prompt tokens; counted as the prompt's answered requests give "
                         f"them, {n}")


def sent_once(attempts: list[dict], notes: list[str]) -> None:
    """A crash the runner moved back to a broken stream (`found_by`) records the sending that
    stream's row records already: when the row counts that sending's prompt tokens, the crash
    weighs none, so that the crash rule counts each sending once; a row that counts none leaves
    the crash weighed as Phase H weighs any crash."""
    rows = {sending(a): a["tokens"] for a in attempts if a["answered"]}
    for a in attempts:
        c = a["crash"]
        if c is not None and c.get("found_by") and rows.get(sending(a), 0) > 0:
            a["tokens"] = 0
            notes.append(f"{a['round']} {a['arm']} rep{a['block']} {a['tag']} attempt {a['attempt']}: its crash, "
                         f"found by {c['found_by']}, is the sending its row counts, and weighs no tokens of its own")


def table(attempts: list[dict], rounds=ROUNDS) -> dict:
    """(arm, block, tag) -> the counted answered attempt, the first in round order."""
    return G.table(attempts, rounds)


def left_out(tab: dict) -> set:
    """Prompts for which a counted request generated fewer than 32 tokens or ended
    other than by length or stop: out of every comparison."""
    return H.left_out(tab)


def baseline_named(attempts: list[dict]) -> list[dict]:
    """Attempts with the baseline under g_report's name, for its rules."""
    return [dict(a, arm=G.BASE) if a["arm"] == BASE else a for a in attempts]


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
class Data:
    """The counted requests of a reading: rows by (arm, block, tag), prompts left out,
    and each streamed request's windows placed from its steps."""

    def __init__(self, tab: dict, out: set, order: list[str]):
        self.tab, self.out, self.order = tab, out, list(order)
        self._w: dict = {}

    def row(self, arm, b, p):
        a = self.tab.get((arm, b, p))
        return a["row"] if a else None

    def lr(self, arm, b, p):
        r = self.row(arm, b, p)
        return D.rate(r) if r else None

    def windows(self, arm, b, p):
        key = (arm, b, p)
        if key not in self._w:
            r = self.row(arm, b, p)
            s = r.get("stream") if r else None
            self._w[key] = IS.windows(s["steps"], r.get("predicted_n")) if isinstance(s, dict) else None
        return self._w[key]

    def window(self, arm, b, p, w):
        ws = self.windows(arm, b, p)
        return ws[w - 1] if ws else None

    def lw(self, arm, b, p, w):
        """log of window w's rate, or None when the window is not reached or not placed."""
        x = self.window(arm, b, p, w)
        return math.log(x["rate"]) if x and x["reached"] and x["placed"] and x["rate"] else None

    def build(self, fn, units) -> tuple[dict, list[str]]:
        vals, gone = {}, []
        for p in units:
            if p in self.out:
                gone.append(p)
                continue
            for b in range(REPEATS):
                v = fn(p, b)
                if v is not None:
                    vals[(p, b)] = v
        return vals, gone

    def d(self, arm, ref, units=None):
        """arm against ref, log whole-response rate, per (prompt, block)."""
        def f(p, b):
            x, y = self.lr(arm, b, p), self.lr(ref, b, p)
            return x - y if x is not None and y is not None else None
        return self.build(f, self.order if units is None else units)

    def w1(self, arm, ref):
        """arm against ref, log window-1 rate (the whole response when it is shorter)."""
        def f(p, b):
            x, y = self.lw(arm, b, p, 1), self.lw(ref, b, p, 1)
            return x - y if x is not None and y is not None else None
        return self.build(f, self.order)

    def q2(self, arm, w):
        """Question 2: the log ratio of arm to the baseline in window w less the same
        in window 1, over the pairs in which both responses reached window w."""
        def f(p, b):
            # lw is None for a window not reached (bench/i_stream.py's `windows`)
            v = [self.lw(arm, b, p, w), self.lw(BASE, b, p, w), self.lw(arm, b, p, 1), self.lw(BASE, b, p, 1)]
            return (v[0] - v[1]) - (v[2] - v[3]) if None not in v else None
        return self.build(f, self.order)


def estimate(vals: dict, level: float, gone, units, max_out: int | None = None, min_units: int | None = None) -> dict:
    """g_report's estimator over prompts: three blocks a prompt; judged with at most
    `max_out` of the units left out or short, or with at least `min_units` kept."""
    units = tuple(units)
    need = min_units if min_units is not None else len(units) - max_out
    return G.estimate(vals, level, gone, min_blocks=MIN_BLOCKS, min_docs=need, units=units)


def known_negative_est(vals: dict, gone, units, max_out: int = MAX_OUT) -> dict:
    """The known negative: the per-block means over the kept prompts and their
    blocks-only 90 % interval, as analysis/a_report.py's noise floor."""
    est = estimate(vals, KN_LEVEL, gone, units, max_out)
    pb = est.get("pb") or []
    if est["m"] is None or len(pb) < 2:
        est.update(judged=False, m=None, lo=None, hi=None, se=None, df=None)
        return est
    m = st.mean(pb)
    se = st.stdev(pb) / math.sqrt(len(pb))
    lo, hi = A.interval(m, se, len(pb) - 1, KN_LEVEL)
    est.update(m=m, se=se, df=len(pb) - 1, lo=lo, hi=hi)
    return est


def h_values(arm: str, ref: str, order: list[str]) -> tuple[dict, set]:
    """Phase H's per (prompt, block) log ratio of arm to ref, and its prompts left out."""
    rows, out = phase_h()
    vals = {}
    for p in order:
        for b in range(H.REPEATS):
            x, y = rows.get((arm, b, p)), rows.get((ref, b, p))
            if x and y:
                vals[(p, b)] = D.rate(x) - D.rate(y)
    return vals, out


def session_diff(vals_i: dict, gone_i, vals_h: dict, out_h: set, order: list[str], level: float) -> dict:
    """Question 3(b): per prompt, this run's mean over its blocks less Phase H's mean
    over its six, averaged over the prompts kept in both, with a prompt term and each
    run's block term and Welch-Satterthwaite degrees of freedom."""
    per_i: dict = {}
    per_h: dict = {}
    for (p, b), v in vals_i.items():
        per_i.setdefault(p, {})[b] = v
    for (p, b), v in vals_h.items():
        per_h.setdefault(p, {})[b] = v
    gone = [p for p in order if p in set(gone_i) or p in out_h]
    short = [p for p in order if p not in gone and (len(per_i.get(p, {})) < MIN_BLOCKS
                                                     or len(per_h.get(p, {})) < H.MIN_BLOCKS)]
    kept = [p for p in order if p not in gone and p not in short]
    est = {"docs": kept, "gone": gone, "short": short, "judged": len(kept) >= len(order) - MAX_OUT,
           "m": None, "lo": None, "hi": None, "se": None, "df": None, "level": level}
    bi = sorted({b for p in kept for b in per_i[p]})
    bh = sorted({b for p in kept for b in per_h[p]})
    if len(kept) < 2 or len(bi) < 2 or len(bh) < 2:
        est["judged"] = False
        return est
    dp = [st.mean(per_i[p].values()) - st.mean(per_h[p].values()) for p in kept]
    pbi = [st.mean([per_i[p][b] for p in kept if b in per_i[p]]) for b in bi]
    pbh = [st.mean([per_h[p][b] for p in kept if b in per_h[p]]) for b in bh]
    P = len(kept)
    vp, vbi, vbh = st.variance(dp) / P, st.variance(pbi) / len(bi), st.variance(pbh) / len(bh)
    se = math.sqrt(vp + vbi + vbh)
    den = vp ** 2 / (P - 1) + vbi ** 2 / (len(bi) - 1) + vbh ** 2 / (len(bh) - 1)
    df = se ** 4 / den if den > 0 else P - 1
    m = st.mean(dp)
    lo, hi = A.interval(m, se, df, level)
    est.update(m=m, se=se, df=df, lo=lo, hi=hi, blocks=len(bi), blocks_h=len(bh))
    return est


def comparisons(data: Data, long: list[str] | None) -> list[dict]:
    """Every registered comparison, estimated, in the families' order."""
    o = data.order
    out = []

    def add(family, key, label, arms, est):
        out.append({"family": family, "key": key, "arm": label, "arms": arms, "est": est})
    vals, gone = data.d(N2, NOSTREAM)
    add("known negative", "kn", f"{N2} against {NOSTREAM}", (N2, NOSTREAM), known_negative_est(vals, gone, o))
    for arm in (N1, N2):
        vals, gone = data.d(arm, BASE)
        add("positive", arm, f"{arm} against {BASE}", (arm, BASE), estimate(vals, POS_LEVEL, gone, o, MAX_OUT))
    vals, gone = data.d(N1, N2)
    add("choice", "all", f"{N1} against {N2}, the 100 prompts", (N1, N2), estimate(vals, CHOICE_LEVEL, gone, o, MAX_OUT))
    if long:
        vals, gone = data.d(N1, N2, long)
        e = estimate(vals, CHOICE_LEVEL, gone, long, MAX_OUT_LONG)
    else:
        e = estimate({}, CHOICE_LEVEL, [], [], min_units=1)
    add("choice", "long", f"{N1} against {N2}, the long set", (N1, N2), e)
    for arm in (N1, N2):
        for w in (2, 3):
            vals, gone = data.q2(arm, w)
            add("window", (arm, w), f"{arm} against {BASE}, window {w} over window 1", (arm, BASE),
                estimate(vals, Q2_LEVEL, gone, o, min_units=MIN_WINDOW))
    vals, gone = data.w1(N2, BASE)
    e = estimate(vals, H_POS_LEVEL, gone, o, MAX_OUT)
    add("phase h verdict", "faster", f"window 1, {N2} against {BASE}: faster", (N2, BASE), e)
    add("phase h verdict", "eligible", f"window 1, {N2} against {BASE}: eligible", (N2, BASE), e)
    vals, gone = data.w1(N1, N2)
    add("phase h verdict", "slower", f"window 1, {N1} against {N2}: depth 1 more than 2 % slower", (N1, N2),
        estimate(vals, H_CHOICE_LEVEL, gone, o, MAX_OUT))
    for arm, ref in ((N2, BASE), (N1, N2)):
        vals, gone = data.w1(arm, ref)
        vh, outh = h_values(arm, ref, o)
        add("phase h difference", (arm, ref), f"window 1, {arm} against {ref}, this run over Phase H", (arm, ref),
            session_diff(vals, gone, vh, outh, o, Q3_LEVEL))
    return out


def verdict(c: dict) -> str:
    fam, e = c["family"], c["est"]
    if fam == "known negative":
        return "within 0.99 to 1.01" if e["lo"] >= KN_LO and e["hi"] <= KN_HI else "not within 0.99 to 1.01"
    if fam == "positive":
        return "faster" if e["lo"] > 0 else "not shown faster"
    if fam == "choice":
        return SHOWN if e["hi"] < NEAR_BEST else "not shown more than 2 % slower"
    if fam == "window":
        return "falls" if e["hi"] < 0 else "rises" if e["lo"] > 0 else "neither shown"
    if fam == "phase h verdict":
        hit = {"faster": e["lo"] > 0, "eligible": e["lo"] > WORTH_IT, "slower": e["hi"] < NEAR_BEST}[c["key"]]
        return "recurs" if hit else "does not recur"
    if fam == "phase h difference":
        return "differs from Phase H" if e["lo"] > 0 or e["hi"] < 0 else "no difference shown"
    raise ValueError(fam)


def judge(comps: list[dict], failing: set, gated: bool) -> str:
    """Each comparison's verdict, or why it has none: the run's gates, an arm failing
    the crash rule, too few prompts, and for every comparison but the known
    negative's, the known negative not holding. Returns the known negative's state."""
    def why_not(c):
        if gated:
            return "no verdicts in this run"
        bad = [a for a in c["arms"] if a in failing]
        if bad:
            return f"{', '.join(bad)} failing the crash rule"
        e = c["est"]
        if not e["judged"]:
            return (f"{len(e['docs'])} prompts kept ({len(e['gone'])} left out, {len(e['short'])} short of "
                    f"{MIN_BLOCKS} blocks or of the pairs it needs)")
        return None
    kc = comps[0]
    assert kc["family"] == "known negative"
    kc["why"] = why_not(kc)
    kc["judged"] = kc["why"] is None
    kc["verdict"] = verdict(kc) if kc["judged"] else None
    kn = ("holds" if kc["verdict"] == "within 0.99 to 1.01" else "fails") if kc["judged"] else "not judged"
    for c in comps[1:]:
        why = why_not(c)
        if why is None and kn != "holds":
            why = f"the known negative {'fails' if kn == 'fails' else 'is not judged'}: no verdict but its own"
        c["why"] = why
        c["judged"] = why is None
        c["verdict"] = verdict(c) if why is None else None
    return kn


# ---- crashes ------------------------------------------------------------------------
def crash_rule(attempts: list[dict]) -> dict:
    """Per MTP arm: g_report's crash rule on its attempts and the baseline's, under
    g_report's names, so that each is tested against the baseline."""
    out = {}
    for arm in MTP:
        names = {BASE: G.BASE, arm: G.MTP[1]}
        mine = [dict(x, arm=names[x["arm"]]) for x in attempts if x["arm"] in names]
        out[arm] = {**G.crash_rule(mine)[G.MTP[1]], "against": BASE}
    return out


def crash_counts_as(c: dict, arm: str) -> str | None:
    return G.crash_counts_as(c, G.BASE if arm == BASE else arm)


# ---- the decision -------------------------------------------------------------------
def by_key(comps: list[dict]) -> dict:
    return {(c["family"], c["key"]): c for c in comps}


def decision(comps: list[dict], failing: set, gated: bool, kn: str) -> dict:
    """The registered decision: the depth later phases use, and what the README says."""
    by = by_key(comps)
    out = {"taken": False, "setting": "depth 2", "why": "", "readme": []}
    faster = any(by[("positive", a)]["judged"] and by[("positive", a)]["verdict"] == "faster" for a in (N1, N2))
    if gated or kn != "holds" or not faster:
        out["why"] = ("no verdicts in this run" if gated else
                      f"the known negative {'fails' if kn == 'fails' else 'is not judged'}" if kn != "holds" else
                      f"neither {N1} nor {N2} is shown faster than no speculation over whole responses")
        bad = [a for a in (N2, NOSTREAM) if a in failing]
        if bad:
            out["setting"] = "no speculation"
            out["readme"].append(f"Later phases run without speculation until a registered rerun: {', '.join(bad)} "
                                 f"failed the crash rule in Phase I, and no decision was taken ({out['why']}).")
        else:
            out["readme"].append(f"No decision was taken ({out['why']}): Phase H's setting, the #33778 build at "
                                 f"depth 2, stays.")
        return out
    out["taken"] = True
    ch = [by[("choice", "all")], by[("choice", "long")]]
    shown = all(c["judged"] and c["verdict"] == SHOWN for c in ch)

    def not_eligible(arm):
        c = by[("positive", arm)]
        if arm in failing:
            return f"{arm} failed the crash rule"
        if not c["judged"]:
            return f"{arm} against the baseline was not judged ({c['why']})"
        if not c["est"]["lo"] > WORTH_IT:
            return f"{arm}'s lower bound against the baseline, {G.ratio(c['est']['lo'])}, is not above 1.01"
        return None
    e1, e2 = not_eligible(N1), not_eligible(N2)
    if shown:
        out["setting"] = "depth 2" if e2 is None else "depth 1" if e1 is None else "no speculation"
    else:
        out["setting"] = "depth 1" if e1 is None else "depth 2" if e2 is None else "no speculation"
    if out["setting"] == "depth 1" and not shown:
        unjudged = [c for c in ch if not c["judged"]]
        if unjudged:
            out["readme"].append("Depth 1: question 1 could not be judged on " + " and ".join(
                f"{'the 100 prompts' if c['key'] == 'all' else 'the long set'} ({c['why']})" for c in unjudged)
                + ", and was read as not shown, so Phase A's rule keeps the smaller depth.")
        else:
            out["readme"].append("Depth 1: depth 1 was not shown more than 2 % slower than depth 2 on both sets "
                                 "with responses of up to 2,048 tokens, so Phase A's rule gives depth 1.")
    elif out["setting"] == "depth 1":
        out["readme"].append(f"Depth 1: depth 1 was shown more than 2 % slower than depth 2 on both sets, but depth 2 "
                             f"was not eligible ({e2}) and depth 1 was.")
    elif out["setting"] == "depth 2" and shown:
        out["readme"].append("Depth 2: depth 1 was shown more than 2 % slower than depth 2 on both sets.")
    elif out["setting"] == "depth 2":
        out["readme"].append(f"Depth 2: depth 1 was not eligible ({e1}).")
    else:
        bad = [a for a in (N1, N2) if a in failing]
        why = (["MTP was not shown more than 1 % faster on these prompts, with responses of up to 2,048 tokens, "
                "on this host"] if len(bad) < 2 else []) + ([f"{', '.join(bad)} failed the crash rule"] if bad else [])
        out["readme"].append(f"No speculation: {'; '.join(why)}.")
    return out


# ---- predictions --------------------------------------------------------------------
def predictions(comps: list[dict], failing: set, gated: bool, kn: str, material: list[str]) -> list[tuple[str, str]]:
    """Each registered prediction scored: (statement, outcome). A prediction is not
    scored when a comparison it uses has no verdict or an arm it involves fails the
    crash rule; in a run without verdicts prediction 1 alone is scored, on the
    known negative's interval, when it was judged and the run's prompt file and
    build are the registered ones."""
    by = by_key(comps)
    rng = registered_ranges()
    out = []
    kc = by[("known negative", "kn")]
    e = kc["est"]
    name = "1. the known negative holds: its 90 % interval within 0.99 to 1.01"
    if not gated:
        res = ("hit" if kc["verdict"] == "within 0.99 to 1.01" else "miss") if kc["judged"] else \
            f"not scored: {kc['why']}"
    elif e["judged"] and not material and not set(kc["arms"]) & failing:
        res = "hit" if e["lo"] >= KN_LO and e["hi"] <= KN_HI else "miss"
    else:
        res = ("not scored: no verdicts in this run, and the run's prompt file or build is not the registered one"
               if e["judged"] and material else
               "not scored: the known negative is not judged")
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

    def r2(c):
        return D.round2(math.exp(c["est"]["m"]))
    pos = [by[("positive", a)] for a in (N1, N2)]
    out.append(scored("2. both MTP arms faster than the baseline over whole responses, and both eligible", pos,
                      lambda c: c["verdict"] == "faster" and c["est"]["lo"] > WORTH_IT))
    ch = [by[("choice", "all")], by[("choice", "long")]]
    r3 = rng.get(3)
    if r3 is None:
        out.append(("3. the point estimates over whole responses", "not scored: the registration's ranges not read"))
    else:
        cs = pos + ch
        keys = ["pos " + N1, "pos " + N2, "all", "long"]
        name, res = scored("3. over whole responses, rounded to two decimals: " + ", ".join(
            f"{c['arm']} {r3[k][0]:.2f} to {r3[k][1]:.2f}" for c, k in zip(cs, keys)), cs,
            lambda c: D.rounds_within(math.exp(c["est"]["m"]), r3[keys[cs.index(c)]]))
        if res in ("hit", "miss"):
            res += " (" + ", ".join(f"{c['arm']} {r2(c)}" for c in cs) + ")"
        out.append((name, res))
    name, res = scored("4. the choice shows depth 1 more than 2 % slower over the 100 prompts and not over the long "
                       "set, so the two-set rule gives depth 1", ch,
                       lambda c: (c["verdict"] == SHOWN) == (c["key"] == "all"))
    if res in ("hit", "miss"):
        res += f" ({ch[0]['verdict']}; {ch[1]['verdict']})"
    out.append((name, res))
    win = [by[("window", (a, w))] for a in (N1, N2) for w in (2, 3)]
    r5 = rng.get(5)
    if r5 is None:
        out.append(("5. MTP's gain in windows 2 and 3 over window 1", "not scored: the registration's range not read"))
    else:
        name, res = scored(f"5. MTP's gain in windows 2 and 3 over window 1 rounds to {r5[0]:.2f} to {r5[1]:.2f} at "
                           f"each depth, and no change is shown either way", win,
                           lambda c: D.rounds_within(math.exp(c["est"]["m"]), r5) and c["verdict"] == "neither shown")
        if res in ("hit", "miss"):
            res += " (" + ", ".join(f"{c['arm']} {r2(c)}, {c['verdict']}" for c in win) + ")"
        out.append((name, res))
    r6 = rng.get(6)
    q3 = [by[("phase h verdict", k)] for k in ("faster", "eligible", "slower")]
    q3b = [by[("phase h difference", (N2, BASE))], by[("phase h difference", (N1, N2))]]
    if r6 is None:
        out.append(("6. window 1 against Phase H", "not scored: the registration's numbers not read"))
    else:
        want = {q3[0]["arm"]: r6[0], q3[2]["arm"]: r6[1]}

        def ok6(c):
            if c["family"] == "phase h verdict":
                return c["verdict"] == "recurs" and (c["arm"] not in want
                                                     or D.round2(math.exp(c["est"]["m"])) == D.round2(want[c["arm"]]))
            return c["verdict"] == "no difference shown"
        name, res = scored(f"6. on window 1, {N2} over {BASE} rounds to {r6[0]:.2f} and {N1} over {N2} to "
                           f"{r6[1]:.2f}; Phase H's three verdicts recur; neither ratio is shown to differ from Phase H",
                           q3 + q3b, ok6)
        if res in ("hit", "miss"):
            res += (f" ({r2(q3[0])}, {r2(q3[2])}; " + ", ".join(c["verdict"] for c in q3 + q3b) + ")")
        out.append((name, res))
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
        why.append("env.txt records no passing control from a Phase I load pilot")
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


def median(xs):
    xs = [x for x in xs if x is not None]
    return st.median(xs) if xs else None


def described(run_dir: Path, data: dict, tab: dict, out: set, comps: list[dict], gd: Data) -> None:
    """Phase I's "Described, not judged"."""
    print("\n## Described, not judged")
    o = data["order"]
    long = data.get("long") or []
    # the known negative over the long set and over the requests that reached 2,048 tokens
    vals, gone = gd.d(N2, NOSTREAM, long)
    e = known_negative_est(vals, gone, long, MAX_OUT_LONG) if long else None
    print("- the known negative over the long set: "
          + (f"{G.ratio(e['m'])} ({G.ratio(e['lo'])} to {G.ratio(e['hi'])}, 90 %), {len(e['docs'])} prompts"
             if e and e["m"] is not None else "not estimable"))
    full = {k: v for k, v in gd.d(N2, NOSTREAM)[0].items()
            if gd.row(N2, k[1], k[0])["predicted_n"] == MAX_TOKENS
            and gd.row(NOSTREAM, k[1], k[0])["predicted_n"] == MAX_TOKENS}
    e = known_negative_est(full, [], o, len(o) - 2)
    print(f"- the known negative over the {len(full)} request pairs that reached {MAX_TOKENS:,} tokens: "
          + (f"{G.ratio(e['m'])} ({G.ratio(e['lo'])} to {G.ratio(e['hi'])}, 90 %)" if e["m"] is not None
             else "not estimable"))
    # the two depth-2 arms' texts
    same = tot = 0
    divs = []
    for (a, b, t), x in tab.items():
        if a != N2 or (NOSTREAM, b, t) not in tab:
            continue
        tot += 1
        d = A.first_divergence(A.text(x["row"]), A.text(tab[(NOSTREAM, b, t)]["row"]))
        same += d == -1
        if d != -1:
            divs.append(d)
    print(f"- {N2} against {NOSTREAM}: identical text in {same} of {tot} request pairs; median first differing "
          f"character {st.median(divs) if divs else '-'}")
    # each arm's rate and tokens a step by window
    for arm in STREAMED:
        parts = []
        for w, last in IS.WINDOWS:
            xs = [gd.window(arm, a["block"], a["tag"], w) for a in tab.values() if a["arm"] == arm]
            xs = [x for x in xs if x and x["reached"] and x["placed"]]
            parts.append(f"window {w} {len(xs)} requests, median {GM.fmt(median(x['rate'] for x in xs), '.1f')} "
                         f"tok/s, tokens a step {GM.fmt(mean(x['tokens_a_step'] for x in xs))}")
        print(f"- {arm}: " + "; ".join(parts))
    # the ratios weighted by tokens
    for arm, ref in ((N1, BASE), (N2, BASE), (N1, N2), (N2, NOSTREAM)):
        keys = [(b, t) for (a, b, t) in tab if a == arm and (ref, b, t) in tab and t not in out]

        def tot_rate(x):
            n = sum(tab[(x, b, t)]["row"]["predicted_n"] for b, t in keys)
            ms = sum(tab[(x, b, t)]["row"]["predicted_ms"] for b, t in keys)
            return n / ms if ms else None
        ra, rb = tot_rate(arm), tot_rate(ref)
        print(f"- weighted by tokens, {arm} against {ref}: {GM.fmt(ra / rb if ra and rb else None, '.4f')} over "
              f"{len(keys)} request pairs")
    # lengths
    for arm in ARMS:
        rows = [a["row"] for a in tab.values() if a["arm"] == arm]
        print(f"- {arm}: {len(rows)} counted requests, {sum(r['predicted_n'] >= 1024 for r in rows)} reached 1,024 "
              f"tokens, {sum(r['predicted_n'] >= MAX_TOKENS for r in rows)} reached {MAX_TOKENS:,}, "
              f"{sum(r['predicted_n'] >= MAX_TOKENS and not (r.get('content') or '').strip() for r in rows)} cut "
              f"there with no answer text")
    # every comparison by kind
    kinds = sorted({m["kind"] for m in data["meta"].values() if m.get("kind")})
    fns = [(c["arm"], v) for c, v in zip(comps, comparison_values(gd, long))]
    print("- every comparison by kind (the mean of its per-request values over the kind's prompts):")
    for k in kinds:
        print(f"  - {k}: " + "; ".join(
            f"{arm} {G.ratio(mean(x for (p, _), x in vals.items() if data['meta'][p]['kind'] == k))}"
            for arm, vals in fns))
    # the window ends placed late and the tokens without a chunk of their own
    for arm in STREAMED:
        late = {w: 0 for w in (1, 2)}
        placed = {w: 0 for w in (1, 2)}
        miss = []
        for a in tab.values():
            if a["arm"] != arm:
                continue
            for w in (1, 2):
                x = gd.window(arm, a["block"], a["tag"], w)
                if x and x["reached"] and not x["whole"] and x["placed"]:
                    placed[w] += 1
                    late[w] += x["late_by"] > DEPTH[arm]
            miss.append((a["row"].get("stream") or {}).get("tokens_without_chunk") or 0)
        print(f"- {arm}: window ends placed more than {DEPTH[arm]} tokens past the window's last token: window 1 "
              f"{late[1]} of {placed[1]}, window 2 {late[2]} of {placed[2]}; tokens without a chunk of their own "
              f"{sum(miss)} over {len(miss)} requests (most in one {max(miss) if miss else 0})")
    # the client's receive times
    for arm in STREAMED:
        ratio, gap = [], []
        for a in tab.values():
            s = (a["row"].get("stream") or {}).get("steps") if a["arm"] == arm else None
            if not s or len(s) < 3:
                continue
            ts = [x[4] for x in s]
            server = s[-1][1] - s[0][1]
            if server > 0:
                ratio.append((ts[-1] - ts[0]) / server)
            gap.append(max(y - x for x, y in zip(ts, ts[1:])))
        print(f"- {arm}, the client's receive times: median client span over server span between the first and last "
              f"step ends {GM.fmt(median(ratio), '.4f')}, median longest gap between step ends "
              f"{GM.fmt(median(gap), '.1f')} ms, over {len(ratio)} requests")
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


def comparison_values(gd: Data, long) -> list[dict]:
    """Each comparison's per (prompt, block) values, in `comparisons`' order (Phase H's
    run left out of the differences)."""
    out = [gd.d(N2, NOSTREAM)[0], gd.d(N1, BASE)[0], gd.d(N2, BASE)[0], gd.d(N1, N2)[0],
           gd.d(N1, N2, long or [])[0]]
    out += [gd.q2(a, w)[0] for a in (N1, N2) for w in (2, 3)]
    out += [gd.w1(N2, BASE)[0], gd.w1(N2, BASE)[0], gd.w1(N1, N2)[0], gd.w1(N2, BASE)[0], gd.w1(N1, N2)[0]]
    return out


def reading(run_dir: Path, data: dict) -> int:
    attempts = data["attempts"]
    tab = table(attempts)
    out = left_out(tab)
    gd = Data(tab, out, data["order"])
    why = gates(run_dir, data)
    print(f"# Phase I, {run_dir.name}: {len(tab)} of {REPEATS * len(ARMS) * len(data['order'])} requests counted")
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
    print(f"- the long set: {len(data['long'] or [])} prompts")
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
              f"{c.get('location')}, {a['tokens']} prompt tokens, Xid lines {c.get('xid_lines')}"
              + (f"; its server outlived the wait after this stream broke and refused or closed {c['found_by']}, "
                 f"which was sent again" if c.get("found_by") else ""))
    print("\nBy arm and class (as counted):")
    for arm in ARMS:
        n = {k: sum(1 for a in crashes if a["arm"] == arm and crash_counts_as(a["crash"], arm) == k)
             for k in ("P", "D", "O", None)}
        if any(n.values()):
            print(f"- {arm}: P {n['P']}, D {n['D']}, O {n['O']}, unreadable (baseline) {n[None]}")
    print("\n### The crash rule (D and O crashes, weighted by the prompt tokens sent, each MTP arm against the "
          "baseline)")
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
    comps = comparisons(gd, data["long"])
    kn = judge(comps, failing, gated)
    if why:
        print("\nNo verdicts: " + "; ".join(why) + ".")
    print("\n## The families")
    print("| family | comparison | prompts | blocks | ratio | interval | df | verdict |")
    print("|---|---|---|---|---|---|---|---|")
    for c in comps:
        print(row_of(c))
    if not gated and kn != "holds":
        print(f"\nThe known negative {'fails' if kn == 'fails' else 'is not judged'}: no comparison but it gives a "
              f"verdict.")

    print("\n## Decision")
    dec = decision(comps, failing, gated, kn)
    if not dec["taken"]:
        print(f"- no decision ({dec['why']}): " + ("later phases run without speculation"
                                                   if dec["setting"] == "no speculation"
                                                   else "Phase H's setting, the #33778 build at depth 2, stays"))
    else:
        print(f"- later phases: the #33778 build, {dec['setting']}; the setting applies to one request at a time, "
              f"with thinking on, on prompts below 65,536 tokens; responses past 2,048 tokens were not measured")
    for line in dec["readme"]:
        print(f"- the README says: {line}")
    print("- requests of 65,536 tokens or more keep Phase G's depth 1, and phases with thinking off or requests in "
          "flight keep depth 1; questions 2 and 3 change nothing")
    print("- measured with the card at stock clocks (both offsets at 0)")

    print("\n## Predictions")
    for name, res in predictions(comps, failing, gated, kn, data["material"]):
        print(f"- {name}: {res}")
    described(run_dir, data, tab, out, comps, gd)
    return 1 if gated else 0


def main(argv: list[str]) -> int:
    if argv[:1] == ["--retries"]:
        if len(argv) != 3 or argv[1] not in ("1", "2"):
            print("usage: i_report.py --retries 1|2 RUN_DIR", file=sys.stderr)
            return 2
        try:
            for arm, b, tags in retries(Path(argv[2]), int(argv[1])):
                print(f"{arm} {b} {','.join(tags)}")
        except SystemExit as e:
            print(e, file=sys.stderr)
            return 1
        return 0
    if len(argv) != 1:
        print("usage: i_report.py RUN_DIR | --retries 1|2 RUN_DIR", file=sys.stderr)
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
