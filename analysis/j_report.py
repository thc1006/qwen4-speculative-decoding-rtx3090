"""Phase J's reading, as PREREGISTRATION.md's "## Phase J:" section fixes it.

    python3 analysis/j_report.py results/j1_<stamp>
    python3 analysis/j_report.py --retries N results/j1_<stamp>
        the requests bench/run_d.sh sends again in retry round N (1 after the
        square, 2 after the first round): one line per arm-run, `ARM BLOCK
        TAG,TAG,...`, the arm-run's requests with no counted attempt so far, in
        Phase G's order. An arm-run whose round-N directory exists has run that
        round and is not listed again.

One 6 x 6 Williams square on the #33778 build: `baseline-pr33778-mtp1207`, the
old file at depth 1 (`spec-mtpe-n1-pr33778`), the new file at depths 1, 2 and 3
(`spec-mtpe-nN-pr33778-mtp1207`), whose requests are streamed, and
`spec-mtpe-n2-pr33778-mtp1207-nostream`, the new file's depth-2 server with its
requests not streamed. Each arm-run sends Phase G's eight documents at 65,536
tokens and at the top level the addendum's `J_CTX` gives (113,664, or 105,472
under the memory fallback), in Phase G's order. The planning definitions are
analysis/j2_predictions.py's, imported here: the arm names, the levels, the rule
of question 1 (`rule`), the fallback and the decision with its unknowns
(`setting`).

A request counts as in Phase G (analysis/g_report.py's checks of a counted
request's server, Phase G's argv at the run's context on the #33778 build's
binary), when its server's log names the build's commit and its libraries are
the record's, its log names its arm's file and an MTP server creates its draft
context against that file, its prompt tokens are the manifest's, its batch starts
the computed ones and no `Drafts may degrade` line falls inside it, and, when
streamed, only if its stream was read to `data: [DONE]` within the registration's
"Rules" (bench/i_stream.py). The window of cell (document p, level L) is k(p, L),
the fewest tokens any counted request of the five streamed arms generated for p
at L over the six blocks; each streamed request is read over its first k(p, L)
tokens, its end placed by bench/i_stream.py's `window_end`. The estimator is
analysis/g_report.py's with documents as the units: four of the six blocks a
document, at most two of the eight documents left out or short at a level.

Families, Bonferroni within each: the known negative (the depth-2 arm against
its non-streamed twin, whole responses, blocks only over the 16 cells, 90 %,
within 0.99 to 1.01); the positive control and eligibility (the three settings
against the baseline at each level, over the window, 99.17 %, eligible above
1.01 at both levels); question 1 (the old file at depth 1 against the new file at
depths 2 and 3 at each level, over the window, the one-sided 97.5 % upper bound
against 0.98, a candidate passing at both levels); question 2 (the new file at
depth 1 against the old at each level, 97.5 %). Without the known negative
holding, no verdict but its own. Each MTP arm's crash rule is Phase G's against
the baseline; a comparison with an arm that fails it is not judged.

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
import g_report as G  # noqa: E402
import h_report as H  # noqa: E402
import i_report as I  # noqa: E402
import j2_predictions as JP  # noqa: E402
import g_more as GM  # noqa: E402
import m_report as M  # noqa: E402

IS = I.IS                            # bench/i_stream.py
HB = H.HB                            # bench/h_builds.py
ARGV = G.ARGV                        # bench/d_argv_check.py
GP = G.GP                            # analysis/g_predictions.py: own_cause_p, the Williams rows

RUN = "j1"
SEED = JP.SEED
ARMS = JP.ARMS
REPEATS = JP.BLOCKS
BASE, O1, NOSTREAM = JP.BASE, JP.O1, JP.NOSTREAM
NEW = dict(JP.NEW)                   # {depth: spec-mtpe-nN-pr33778-mtp1207}
STREAMED = JP.STREAMED
CANDIDATES = JP.CANDIDATES
SETTINGS = JP.SETTINGS
DEPTH = {BASE: 0, **JP.DEPTH}
MTP = ARMS[1:]
ALT = H.ALT
TOPS = {"114688": 113664, "106496": 105472}
MID = 65536
REG_TOP = 113664                     # the registered top level; the fallback's limit is its
DOCS = JP.DOCS
ROUNDS = G.ROUNDS
MIN_TOKENS = A.MIN_TOKENS            # a request counts with at least 32 tokens, ended by length or stop
MAX_TOKENS = JP.GEN                  # 512
MIN_BLOCKS = JP.MIN_BLOCKS           # four of the six, for a document kept in a comparison
MIN_DOCS = len(DOCS) - JP.MAX_DOCS_OUT
KN_LEVEL = JP.KN_LEVEL               # 90 %, blocks only
PC_LEVEL = JP.PC_LEVEL               # 99.17 %: three settings at two levels
Q1_LEVEL = JP.CHOICE_TWO_SIDED       # 95 % two-sided: one-sided 97.5 %, two candidates
Q2_LEVEL = JP.Q2_LEVEL               # 97.5 %: two levels
WORTH_IT = math.log(JP.WORTH)        # log 1.01: eligibility
NEAR_BEST = math.log(JP.NEAR)        # log 0.98: more than 2 % slower below it
EQUIV = JP.EQUIV                     # the known negative within 1 %
END_GAP = JP.END_GAP                 # the sensitivity reading's windows end 16 tokens earlier
FAR = JP.FAR                         # a cell's k below 0.75 of its responses' median length
WINDOW_S = G.WINDOW_S                # a request sent within 60 s of its server becoming ready
CPUS = G.CPUS
CLIENT_CPUS = [8, 9, 10]
CRASH_P = G.CRASH_P
SHOWN = "the old file at depth 1 more than 2 % slower"
NOT_SHOWN = "not shown more than 2 % slower"
# what each request sends beside Phase G's body ("Requests"): the streamed arms Phase I's three
# fields, the non-streamed arm nothing
REQUEST_BODY = {"streamed": {"stream": True, "stream_options": {"include_usage": True}, "timings_per_token": True},
                "not_streamed": {"stream": False}}
# Phase G's run: its baseline and depth 1, the counterparts of this run's baseline and old file at
# depth 1 (described, not judged), and its committed lengths (k against Phase G's)
RUN_G = JP.RUN_G


# ---- the registration ---------------------------------------------------------------
FORMS = ("J_CTX", "J_MANIFEST_SHA256", "J_REQUEST_LIMITS", "J_FALLBACK")
FORM_LINE = re.compile(r"^[ \t]*`(J_CTX|J_MANIFEST_SHA256|J_REQUEST_LIMITS|J_FALLBACK)=([^`]*)`[ \t]*$")
# bench/run_d.sh's guard of an addendum, its form lines left out: a limit in seconds ("s",
# "second" or "seconds") in either order, the hang's words with a number, a backticked `-c N`
GUARD = re.compile(r"limit[^.]*[0-9]+ s(econds?)?\b|[0-9]+ s(econds?)?\b[^.]*limit|a hang: [0-9]"
                   r"|unanswered within [0-9]|`-c [0-9]+`", re.I)
MANIFEST_FORM = r"`bench/g_prompts_manifest_{ctx}\.json`, sha256 `([0-9a-f]{{64}})`"
HANG_FORM = re.compile(r"is a hang: ([0-9]+) s at 65,536 and ([0-9]+) s at 113,664\.")
OLD_REL = f"models/UD-IQ4_XS/{A.TARGET_NAME}"
SECOND_REL = f"models/UD-IQ4_XS/{A.TARGET_NAME.replace('-00001-of-', '-00002-of-')}"
NEW_FORM = r"`(models/UD-IQ4_XS-mtp1207/[A-Za-z0-9_.-]+-00001-of-00002\.gguf)`, sha256 `([0-9a-f]{64})`, ([0-9,]+) bytes"


def phase_j_section(text: str) -> str:
    """Phase J's section: from its `## Phase J:` heading to the next `## ` heading, its
    `### ` addenda included, as bench/run_d.sh cuts it; "" when there is none."""
    m = re.search(r"^## Phase J:.*?(?=^## |\Z)", text, re.M | re.S)
    return m.group(0) if m else ""


def addenda(sec: str) -> str:
    """The section's addenda: from its first `### ` heading on."""
    m = re.search(r"^### ", sec, re.M)
    return sec[m.start():] if m else ""


def file_form(rel: str) -> str:
    return rf"`({re.escape(rel)})`, sha256 `([0-9a-f]{{64}})`, ([0-9,]+) bytes"


def registered(text: str | None = None) -> dict:
    """Every value bench/run_d.sh reads from Phase J's section, by its rules, with the reasons
    it would refuse the run (`problems`): each form of the section once, the addenda's form
    lines alone on their lines and every mention of their names one of them, the guard, and
    the forms against each other and the section."""
    text = D.read_text(ROOT / "PREREGISTRATION.md") if text is None else text
    sec = phase_j_section(text or "")
    reg = HB.joined(sec)
    out: dict = {"problems": [], "manifest": {}, "record": None, "hang": None, "files": {}, "ctx": None,
                 "manifest_sha": None, "limits": None, "addendum_limits": False, "fallback": False}
    bad = out["problems"]
    if not sec:
        bad.append("PREREGISTRATION.md has no `## Phase J:` section")
        return out

    def once(what, pattern):
        got = re.findall(pattern, reg)
        if len(got) != 1:
            bad.append(f"Phase J's section gives {what} {len(got)} times, not once")
            return None
        return got[0]
    for ctx in TOPS:
        out["manifest"][ctx] = once(f"the prompts' manifest at -c {ctx}", MANIFEST_FORM.format(ctx=ctx))
    out["record"] = once("the builds' record's sha256", HB.REGISTERED.pattern)
    h = once("the hang's limits", HANG_FORM.pattern)
    out["hang"] = (int(h[0]), int(h[1])) if h else None
    for key, pattern in (("old", file_form(OLD_REL)), ("second", file_form(SECOND_REL)), ("new", NEW_FORM)):
        f = once(f"the {key} model file's path, sha256 and size", pattern)
        out["files"][key] = (f[0], f[1], int(f[2].replace(",", ""))) if f else None
    add = addenda(sec)
    lines = add.splitlines()
    forms: dict = {}
    for name in FORMS:
        named = len(re.findall(rf"\b{name}\b", add))
        mine = [m.group(2) for x in lines for m in [FORM_LINE.match(x)] if m and m.group(1) == name]
        if named != len(mine):
            bad.append(f"an addendum to Phase J names {name} {named} times, {len(mine)} of them alone on a line as "
                       f"a backticked `{name}=...`, the one form read")
        if len(mine) > 1:
            bad.append(f"the addenda to Phase J give {name} {len(mine)} times, not once")
        forms[name] = mine[0] if len(mine) == 1 else None
    rest = HB.joined("\n".join(x for x in lines if not FORM_LINE.match(x)))
    if GUARD.search(rest):
        bad.append("an addendum to Phase J gives a limit in seconds or a context other than in its backticked forms")
    c, sha, lim, fb = (forms[x] for x in FORMS)
    if fb is not None and fb != "106496":
        bad.append(f"`J_FALLBACK={fb}`: the fallback is 106496")
    out["fallback"] = fb == "106496"
    if (c is None) != (sha is None):
        bad.append("an addendum to Phase J gives `J_CTX` and `J_MANIFEST_SHA256` together, or neither")
    if c is not None:
        if c not in TOPS:
            bad.append(f"`J_CTX={c}` is not 114688 or 106496")
        else:
            out["ctx"] = c
            if sha != out["manifest"].get(c):
                bad.append(f"`J_MANIFEST_SHA256={sha}` is not the sha256 Phase J's section gives the manifest at -c {c}")
            out["manifest_sha"] = out["manifest"].get(c)
            if c == "106496" and fb is None:
                bad.append("`J_CTX=106496` without `J_FALLBACK=106496`")
            if c == "114688" and fb is not None:
                bad.append("`J_CTX=114688` with `J_FALLBACK=106496`: the forms disagree")
    if lim is not None:
        if c is None:
            bad.append("`J_REQUEST_LIMITS` without `J_CTX`: its top level is the context's")
        else:
            top = int(c) - 1024
            m = re.fullmatch(rf"65536:([1-9][0-9]*),{top}:([1-9][0-9]*)", lim)
            if not m:
                bad.append(f"`J_REQUEST_LIMITS={lim}` is not 65536:A,{top}:B in whole seconds of at least 1")
            else:
                out["limits"] = {MID: int(m.group(1)), top: int(m.group(2))}
                out["addendum_limits"] = True
    if out["limits"] is None and out["hang"] is not None and out["ctx"] in TOPS:
        out["limits"] = {MID: out["hang"][0], TOPS[out["ctx"]]: out["hang"][1]}
    return out


def hang_limits(reg: dict, ctx: str) -> dict | None:
    """The limits a run at -c ctx holds to: the addendum's, else the hang's item, the top
    level's limit holding at 105,472 as at 113,664."""
    if reg.get("addendum_limits") and reg.get("ctx") == ctx:
        return dict(reg["limits"])
    if reg.get("hang") is None or ctx not in TOPS:
        return None
    return {MID: reg["hang"][0], TOPS[ctx]: reg["hang"][1]}


# ---- the prompts --------------------------------------------------------------------
def manifest_path(ctx: str) -> Path:
    """The prompts' manifest of a run at -c ctx (bench/g_prompts.py's manifest_path)."""
    if ctx not in TOPS:
        raise SystemExit(f"-c {ctx!r} is not one of {', '.join(TOPS)}")
    return ROOT / "bench" / f"g_prompts_manifest_{ctx}.json"


def prompt_dir(ctx: str) -> Path:
    if ctx not in TOPS:
        raise SystemExit(f"-c {ctx!r} is not one of {', '.join(TOPS)}")
    return ROOT / "bench" / "g_build" / f"prompts_{ctx}"


def read_manifest(ctx: str) -> dict:
    import json
    try:
        man = json.loads(manifest_path(ctx).read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise SystemExit(f"bench/{manifest_path(ctx).name} cannot be read: {e}")
    if (man.get("lengths") or [None])[-1] != TOPS[ctx]:
        raise SystemExit(f"{manifest_path(ctx).name} gives levels {man.get('lengths')}, not a top level of "
                         f"{TOPS[ctx]} for -c {ctx}")
    return man


def prompt_meta(ctx: str) -> tuple[list[str], dict]:
    """The registered order of an arm-run's 16 tags, Phase G's with the requests at 1,024 and
    16,384 left out, and per tag its document, level, genre and the manifest's count."""
    import json
    man = read_manifest(ctx)
    top = TOPS[ctx]
    src = json.loads((ROOT / "bench" / "g_sources.json").read_text(encoding="utf-8"))
    books = [d["id"] for d in src["documents"] if d["kind"] == "book"]
    code = [d["id"] for d in src["documents"] if d["kind"] == "code"]
    ids = {**{f"b{i + 1}": b for i, b in enumerate(books)}, **{f"c{i + 1}": c for i, c in enumerate(code)}}
    levels = [*G.LOW, top]
    rows = GP.williams(4)
    order, meta = [], {}
    for short, r in zip(DOCS, GP.LEVEL_ROWS):
        for li in rows[r]:
            lv = levels[li]
            if lv not in (MID, top):
                continue
            p = next((x for x in man["prompts"] if x["doc"] == ids.get(short) and x["length"] == lv), None)
            tag = G.tag_of(short, lv)
            meta[tag] = {"doc": short, "doc_id": ids.get(short), "level": lv,
                         "genre": "book" if short.startswith("b") else "code",
                         "tokens": int(p["n_tokens"]["on"]) if p else None}
            order.append(tag)
    return order, meta


# ---- one server, one request --------------------------------------------------------
def arm_file(man: dict, arm: str) -> str | None:
    """The model file an arm's server loads, as the manifest names it: the new file for a
    name with `-mtp1207` (Phase I's `-nostream` taken off first), the old file otherwise."""
    return man.get("alt_target") if D.loads_new_file(arm) else man.get("target")


def j_argv(man: dict, arm: str, ctx: str) -> list[str]:
    """The server's whole argv: the report's (d_report.argv_of, on the arm's build's binary
    and file) with Phase G's `-c ctx -ctk f16 -ctv f16` (bench/d_argv_check.py's g1_argv)."""
    return ARGV.g1_argv(D.argv_of(man, arm), ctx)


def g_depth_argv(man: dict, arm: str, ctx: str) -> list[str]:
    """Phase G's argv of the arm's depth, at depth 3 its depth 2's with `--spec-draft-n-max` 3,
    on the #33778 binary with `-m` the arm's file (bench/d_argv_check.py's phase_g_argv)."""
    sb = man.get("server_bin")
    m2 = {**man, "server_bin": sb.get(ALT) if isinstance(sb, dict) else sb, "target": arm_file(man, arm)}
    return ARGV.phase_g_argv(D, m2, D.stem(arm), ctx)


def server_problem(srv: dict, arm: str, man: dict, want: dict | None, mapped0, ctx: str,
                   n_ubatch: int) -> str | None:
    """Why a server's answered requests do not count, or None: the #33778 build's commit and
    libraries, the run's mapped objects, its arm's file as the model and, in an MTP arm, as its
    draft context's, Phase G's argv at the run's context on the #33778 binary, Phase E's MTP
    checks and Phase G's checks of each context."""
    ident = srv.get("server_identity") or {}
    got = ident.get("commit") or ""
    if want is None:
        return "the builds' record could not be read"
    if not (len(got) >= 7 and want[ALT]["commit"].startswith(got)):
        return f"its server log names commit {got!r}, not the {ALT} build's {want[ALT]['commit'][:9]}"
    if srv.get("server_lib_sha256") != want[ALT]["lib_sha256"]:
        return f"its shared libraries are not the {ALT} build's record's"
    if mapped0 is not None and D.mapped_sig(srv) != mapped0:
        return "its server mapped other shared objects than the run's first server"
    f = arm_file(man, arm)
    if not M.same_path(ident.get("model_path"), f):
        return f"its server log names the model {ident.get('model_path')!r}, not its arm's file {f!r}"
    draft = ident.get("mtp_draft_model")
    if D.is_mtp(arm):
        if not M.same_path(draft, f):
            return f"its log creates the MTP draft context against {draft!r}, not its arm's file {f!r}"
    elif draft:
        return f"a baseline whose log creates an MTP draft context, against {draft!r}"
    if srv.get("argv") != j_argv(man, arm, ctx):
        return "its argv differs from the registration"
    if srv.get("argv") != g_depth_argv(man, arm, ctx):
        return "its argv is not Phase G's at its depth"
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
    if (facts.get("n_slots"), facts.get("n_ctx_slot")) != (1, int(ctx)):
        return f"its log shows n_slots {facts.get('n_slots')} and n_ctx_slot {facts.get('n_ctx_slot')}, not 1 and {ctx}"
    mtp = D.is_mtp(arm)
    if mtp:
        if not (facts.get("spec_started") and facts.get("spec_stats_types") == ["draft-mtp"]):
            return "its log does not show draft-mtp starting"
        p = facts.get("spec_params") or {}
        need = {**D.PARAMS[D.stem(arm)], "backend_sampling": 1}
        bad = {k: p.get(k) for k, v in need.items() if D._num(p.get(k)) != v}
        if bad:
            return f"its log shows parameters {bad}, not the registered {need}"
    elif facts.get("spec_lines"):
        return "a baseline whose log shows speculation lines"
    cf = srv.get("ctx_facts") or {}
    n_ctx = 2 if mtp else 1
    ub, seq = cf.get("n_ubatch") or [], cf.get("n_ctx_seq") or []
    if len(ub) != n_ctx or any(x != n_ubatch for x in ub):
        return f"its log shows n_ubatch {ub}, not {n_ubatch} for each of its {n_ctx} contexts"
    if len(seq) != n_ctx or any(x != int(ctx) for x in seq):
        return f"its log shows n_ctx_seq {seq}, not {ctx} for each of its {n_ctx} contexts"
    if (cf.get("kv_k_types") or [])[:2] != ["f16", "f16"]:
        return f"its log shows K types {cf.get('kv_k_types')}, not K (f16) for the target's K/V and indexer"
    return None


def other_file(srv: dict, man: dict, arm: str) -> str | None:
    """What a server's log names other than its arm's file, the model it loads or its MTP
    draft context, answered or not; None when it names nothing else."""
    ident = srv.get("server_identity") or {}
    f = arm_file(man, arm)
    for what, got in (("the model", ident.get("model_path")), ("its MTP draft context", ident.get("mtp_draft_model"))):
        if got and not M.same_path(got, f):
            return f"{what} {got!r}"
    return None


def row_problem(row: dict, arm: str, meta: dict) -> str | None:
    """Why an answered request does not count, its server aside, or None: Phase G's checks of
    the prompt tokens, the batch starts and `Drafts may degrade`, and a streamed request's
    stream (Phase I's "Rules", bench/i_stream.py)."""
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
    if row.get("batch_starts_ok") is not True:
        return f"its batch starts {row.get('batch_starts')} are not the ones computed from the manifest"
    if not ((row.get("predicted_n") or 0) > 0 and (row.get("predicted_ms") or 0) > 0):
        return "a request with no tokens or no decode time"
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
    if row.get("predicted_n") != (final or {}).get("predicted_n"):
        return "its predicted_n is not its stream's final one"
    steps = s.get("steps")
    if not (isinstance(steps, list) and steps and isinstance(final, dict)
            and steps[-1][:2] == [final.get("predicted_n"), final.get("predicted_ms")]):
        return "its steps do not end at its final timings"
    return None


# ---- the run ------------------------------------------------------------------------
def manifest_problems(man: dict, where: str, ctx: str, sha: str | None, order: list[str], arms: list[str],
                      limits: dict | None, square: bool, block: int | None = None) -> list[str]:
    """Every field of a manifest that differs from the registered run, the builds and the
    model files aside (`material_problems`, `model_problems`)."""
    want = {k: v for k, v in A.MANIFEST.items() if k not in ("prompt_set_sha256", "n_prompts", "prompt_set")}
    sb = man.get("server_bin") if isinstance(man.get("server_bin"), dict) else {}
    want.update({"prompt_set": "longctx", "ctx": ctx, "common_args": ARGV.g1_argv(list(A.COMMON), ctx),
                 "hardcap_suffix": None, "arms": {a: D.flags_of(a) for a in arms},
                 "arm_concurrency": {a: 1 for a in arms}, "arm_ctx": {a: ctx for a in arms}, "load_pilot": False,
                 "port": D.PORT, "kv": "f16", "resume": True, "graph_debug": False, "prompt_manifest_sha256": sha,
                 "pilot_set": None, "registered_tags": order, "bin_suffix": f"-{ALT}",
                 "arm_build": {a: ALT for a in arms}, "arm_server_bin": {a: sb.get(ALT) for a in arms},
                 "request_limits": ({str(k): v for k, v in limits.items()} if limits else "the registered limits"),
                 "max_tokens": MAX_TOKENS, "stream": True, "nostream_suffix": D.NOSTREAM_SUFFIX,
                 "arm_streamed": {a: a != NOSTREAM for a in arms}, "request_body": REQUEST_BODY,
                 "client_cpus": CLIENT_CPUS, "model_suffix": D.MODEL_SUFFIX,
                 "arm_target": {a: arm_file(man, a) for a in arms}})
    if square:
        want.update({"schedule_seed": SEED, "order_mode": "williams", "repeats": REPEATS, "only_tags": None,
                     "block": None, "n_prompts": len(order)})
    else:
        want.update({"order_mode": "cyclic", "repeats": 1, "block": block})
    out = [f"{where} manifest {k} is {man.get(k)!r}, the registration {v!r}" for k, v in want.items()
           if man.get(k) != v]
    if set(sb) != set(H.BUILDS):
        out.append(f"{where} manifest server_bin is {man.get('server_bin')!r}, not one binary for each of {H.BUILDS}")
    if "prompt_file" in man:
        out.append(f"{where} manifest names Phase H's prompt file, {man.get('prompt_file')!r}")
    if not square and not (man.get("only_tags") and all(t in order for t in man["only_tags"])):
        out.append(f"{where} manifest only_tags is {man.get('only_tags')!r}, not tags of the registered list")
    gate = man.get("crash_gate")
    if not (isinstance(gate, list) and gate[:3] == ["bash", "bench/gpu_state.sh", "--expect-zeroed"]
            and len(gate) == 4 and gate[3] == man.get("offsets_zeroed")):
        out.append(f"{where} crash gate is {gate!r}, not the zeroed check against the clocks recorded at the zeroing")
    return out


def material_problems(man: dict, where: str, want: dict | None, tree: str | None, rec: str | None) -> list[str]:
    """Where a manifest's builds are not the registered ones."""
    out = []
    if man.get("build_record") != {"path": HB.RECORD_REL, "sha256": rec}:
        out.append(f"{where} read the builds' record {man.get('build_record')!r}, not the registered one")
    if want is None:
        return out
    if man.get("build_expect") != want:
        out.append(f"{where} held its servers to other builds than the record's")
    if man.get("build_tree") != tree:
        out.append(f"{where} names the #33778 tree {man.get('build_tree')!r}, not the record's")
    if man.get("server_sha256") != {b: want[b]["server_sha256"] for b in H.BUILDS}:
        out.append(f"{where} hashed llama-server as {man.get('server_sha256')!r}, not the record's")
    if man.get("server_lib_sha256") != {b: want[b]["lib_sha256"] for b in H.BUILDS}:
        out.append(f"{where} hashed other libraries than the record's when it started")
    return out


def model_problems(man: dict, where: str, reg: dict) -> list[str]:
    """Where a manifest's model files are not the registered ones: the old file's splits and
    the new file's, at the paths Phase J's section gives, with its sha256s, the new file's
    second split the old one's (one inode: the runner hashes it once)."""
    out = []
    files = reg.get("files") or {}
    if any(files.get(x) is None for x in ("old", "second", "new")):
        return ["Phase J's section gives a model file's path, sha256 and size other than once"]
    old, second, new = files["old"], files["second"], files["new"]
    if Path(man.get("target") or "").parts[-2:] != Path(old[0]).parts[-2:]:
        out.append(f"{where} target is {man.get('target')!r}, not the registered {old[0]}")
    if Path(man.get("alt_target") or "").parts[-2:] != Path(new[0]).parts[-2:]:
        out.append(f"{where} alt_target is {man.get('alt_target')!r}, not the registered {new[0]}")

    def by(xs):
        return {Path(x.get("path") or "").parts[-2:]: x.get("sha256") for x in xs or []}
    want_old = {Path(old[0]).parts[-2:]: old[1], Path(second[0]).parts[-2:]: second[1]}
    if by(man.get("target_files")) != want_old:
        out.append(f"{where} the old file's splits hash to {by(man.get('target_files'))}, the registration {want_old}")
    want_new = {Path(new[0]).parts[-2:]: new[1], (Path(new[0]).parts[-2], Path(second[0]).name): second[1]}
    if by(man.get("alt_target_files")) != want_new:
        out.append(f"{where} the new file's splits hash to {by(man.get('alt_target_files'))}, the registration "
                   f"{want_new}")
    return out


def read_builds(reg: dict) -> tuple[dict | None, str | None]:
    if reg.get("record") is None:
        return None, "Phase J's section gives the builds' record's sha256 other than once"
    try:
        return HB.read_record(reg["record"], ROOT), None
    except HB.RecordError as e:
        return None, f"bench/h_builds.py refuses the builds' record: {e}"


def load(run_dir: Path, reg: dict | None = None) -> dict:
    """Every attempt of every request, each marked counted or not, with the run's problems
    (`material`, the registration's reasons for no verdicts but the known negative's
    interval, among them); SystemExit when the square's manifest cannot be read."""
    reg = registered() if reg is None else reg
    problems, material, notes = [], [], []
    man = D.read_json(run_dir / "sq1" / "manifest.json")
    if not isinstance(man, dict):
        raise SystemExit(f"{run_dir}/sq1/manifest.json is missing or not JSON")
    ctx = str(man.get("ctx"))
    if ctx not in TOPS:
        raise SystemExit(f"the square's -c is {ctx!r}, not one of {', '.join(TOPS)}")
    top = TOPS[ctx]
    problems += reg["problems"]
    if reg.get("ctx") != ctx:
        problems.append(f"the square ran at -c {ctx}, and the addendum's `J_CTX` is {reg.get('ctx')!r}")
    order, meta = prompt_meta(ctx)
    sha = reg["manifest"].get(ctx)
    if sha is None:
        material.append(f"Phase J's section gives no single sha256 for the prompts' manifest at -c {ctx}")
    tree = manifest_path(ctx).read_bytes()
    if hashlib.sha256(tree).hexdigest() != sha:
        material.append(f"bench/{manifest_path(ctx).name} in this tree is not the registered manifest")
    import json
    by_file = {p["file"]: p["file_sha256"] for p in json.loads(tree)["prompts"]}
    pdir = prompt_dir(ctx)
    if not pdir.is_dir():
        notes.append(f"bench/g_build/{pdir.name} is not in this tree: the prompt files were not compared with the "
                     f"manifest's sha256")
    for f in sorted(pdir.glob("*.json")) if pdir.is_dir() else []:
        if hashlib.sha256(f.read_bytes()).hexdigest() != by_file.get(f.name):
            material.append(f"{f.name} does not have the manifest's sha256")
    limits = hang_limits(reg, ctx)
    if limits is None:
        problems.append("Phase J's section gives no request limits")
    builds, why = read_builds(reg)
    want = H.expected(builds) if builds is not None else None
    btree = builds[ALT].get("tree") if builds is not None else None
    if builds is None:
        material.append(why)
    problems += manifest_problems(man, "sq1", ctx, sha, order, list(ARMS), limits, square=True)
    material += material_problems(man, "sq1", want, btree, reg.get("record"))
    material += model_problems(man, "sq1", reg)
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
                    problems += manifest_problems(rman, f.parent.name, ctx, sha, order, [arm], limits, square=False,
                                                  block=b)
                    material += material_problems(rman, f.parent.name, want, btree, reg.get("record"))
                    material += model_problems(rman, f.parent.name, reg)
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
    first = [(b, a) for b, row in enumerate(man.get("schedule") or []) for a in row]
    mapped0 = next((D.mapped_sig(s) for b, a in first for s in (records.get(("sq1", a, b)) or {}).get("servers") or []
                    if "error" not in D.mapped_sig(s)), None)
    if mapped0 is None:
        problems.append(f"no {ALT} server records what it mapped, so the libraries in use are unchecked")
    n_ubatch = int(read_manifest(ctx)["server_model"]["n_ubatch"])
    attempts = []
    for (rnd, arm, b), res in records.items():
        servers = {s.get("instance"): s for s in res.get("servers") or []}
        why_srv = {k: server_problem(s, arm, man, want, mapped0, ctx, n_ubatch) for k, s in servers.items()}
        # a server log or draft context naming another file than its arm's: no verdicts ("Rules")
        for k, s in servers.items():
            other = other_file(s, man, arm)
            if other:
                material.append(f"{rnd} {arm} rep{b} instance {k}: its server log names {other}, not its arm's file")
        for r in res.get("rows") or []:
            m = meta.get(r.get("tag")) or {}
            k = r.get("server_instance")
            why = (f"no record of its server instance {k}" if k not in servers else why_srv[k]) \
                or row_problem(r, arm, meta)
            attempts.append({"round": rnd, "arm": arm, "block": b, "tag": r.get("tag"), "doc": m.get("doc"),
                             "level": m.get("level"), "attempt": r.get("attempt"), "instance": k,
                             "since_ready_s": r.get("since_ready_s"), "answered": True, "row": r, "crash": None,
                             "ok": why is None, "why": why or "", "tokens": m.get("tokens") or 0})
        for c in res["crashed"]:
            m = meta.get(c.get("tag")) or {}
            cls = G.crash_class(c.get("xid_codes"), bool(c.get("n4_checkpoint"))) if c.get("kernel_log_read") else "O"
            if c.get("class") != cls:
                notes.append(f"{rnd} {arm} rep{b} {c.get('tag')} attempt {c.get('attempt')}: the runner classed its "
                             f"crash {c.get('class')}, its kernel log and server log give {cls}")
            # a crashed attempt counts its whole prompt; one before its request was sent, none
            attempts.append({"round": rnd, "arm": arm, "block": b, "tag": c.get("tag"), "doc": m.get("doc"),
                             "level": m.get("level"), "attempt": c.get("attempt"),
                             "instance": c.get("server_instance"), "since_ready_s": c.get("since_ready_s"),
                             "answered": False, "row": None, "crash": c, "ok": False, "why": "crashed",
                             "tokens": (m.get("tokens") or 0) if c.get("sent") else 0})
    # a crash the runner moved back to a broken stream weighs none when that stream's row counts it
    I.sent_once(attempts, notes)
    return {"man": man, "ctx": ctx, "top": top, "levels": (MID, top), "order": order, "meta": meta, "reg": reg,
            "problems": problems + material, "material": material, "notes": notes, "attempts": attempts,
            "records": records, "builds": builds, "limits": limits, "xids": D.kernel_xids(run_dir)}


def table(attempts: list[dict], rounds=ROUNDS) -> dict:
    """(arm, block, tag) -> the counted answered attempt, the first in round order."""
    return G.table(attempts, rounds)


def left_out(tab: dict) -> set:
    """(document, level) cells in which a counted request generated fewer than 32 tokens or
    ended other than by length or stop: out of every comparison."""
    return G.left_out(tab)


def baseline_named(attempts: list[dict]) -> list[dict]:
    """Attempts with the baseline under g_report's name, for its rules."""
    return [dict(a, arm=G.BASE) if a["arm"] == BASE else a for a in attempts]


def retries(run_dir: Path, n: int) -> list[tuple[str, int, list[str]]]:
    """(arm, block, tags) for retry round n: each arm-run's requests with no counted attempt in
    the rounds before it, in Phase G's order."""
    data = load(run_dir)
    common = G.common_reason(baseline_named(data["attempts"]))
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


# ---- the window and the estimator ---------------------------------------------------
def k_of(tab: dict, levels) -> dict:
    """{(document, level): (k, the arms that set it)}: the fewest tokens any counted request of
    the five streamed arms generated for the document at the level, over the six blocks; a cell
    no streamed arm answered has no k."""
    out = {}
    for p in DOCS:
        for lv in levels:
            got = [(a["row"]["predicted_n"], a["arm"]) for (arm, _, t), a in tab.items()
                   if arm in STREAMED and t == G.tag_of(p, lv)]
            if got:
                k = min(n for n, _ in got)
                out[(p, lv)] = (k, sorted({x for n, x in got if n == k}, key=ARMS.index))
    return out


def window_of(row: dict, k: int) -> dict:
    """bench/i_stream.py's window of a streamed request's first k tokens, from its steps."""
    s = row.get("stream") or {}
    final = (s.get("closing") or {}).get("timings") or {}
    return IS.window_end(s.get("steps") or [], k, final.get("predicted_n"))


class Data:
    """The counted requests of a reading: rows by (arm, block, tag), cells left out, k by cell,
    and how a request is read: over its window (`gap` tokens before k), or whole."""

    def __init__(self, tab: dict, out: set, top: int, k: dict, gap: int = 0):
        self.tab, self.out, self.top, self.k, self.gap = tab, set(out), top, k, gap
        if gap:
            # a cell whose shortened window would end below 32 tokens is out of this reading
            self.out |= {c for c, (kk, _) in k.items() if kk - gap < MIN_TOKENS}

    def get(self, arm, b, p, lv):
        return self.tab.get((arm, b, G.tag_of(p, lv)))

    def whole(self, arm, b, p, lv):
        a = self.get(arm, b, p, lv)
        return D.rate(a["row"]) if a else None

    def window(self, arm, b, p, lv):
        a = self.get(arm, b, p, lv)
        if not a or (p, lv) not in self.k:
            return None
        w = window_of(a["row"], self.k[(p, lv)][0] - self.gap)
        # tokens a millisecond, as d_report.rate reads a whole response
        return math.log(w["rate"] / 1000.0) if w["placed"] else None

    def d(self, arm, ref, lv, whole=False):
        """arm against ref at one level, per (document, block)."""
        f_ = self.whole if whole else self.window

        def f(p, b):
            x, y = f_(arm, b, p, lv), f_(ref, b, p, lv)
            return x - y if x is not None and y is not None else None
        return G.build(f, (lv,), self.out)


def estimate(vals: dict, level: float, gone) -> dict:
    return G.estimate(vals, level, gone, min_blocks=MIN_BLOCKS, min_docs=MIN_DOCS, units=DOCS)


def known_negative(data: Data) -> dict:
    """The depth-2 arm against its non-streamed twin over whole responses, per block over the
    (document, level) cells kept: a block counts when both arms counted at every cell kept, and
    four such blocks judge it; their mean and a blocks-only 90 % interval (Phase A's noise floor)."""
    cells = [(p, lv) for p in DOCS for lv in (MID, data.top) if (p, lv) not in data.out]
    pb, blocks = [], []
    for b in range(REPEATS):
        v = [data.whole(NEW[2], b, p, lv) for p, lv in cells]
        w = [data.whole(NOSTREAM, b, p, lv) for p, lv in cells]
        if cells and None not in v and None not in w:
            pb.append(st.mean(x - y for x, y in zip(v, w)))
            blocks.append(b)
    out = {"cells": len(cells), "blocks": blocks, "judged": len(pb) >= MIN_BLOCKS, "m": None, "lo": None,
           "hi": None, "se": None, "df": None, "level": KN_LEVEL, "docs": DOCS, "gone": [], "short": [], "pb": pb}
    if len(pb) >= 2:
        m = st.mean(pb)
        se = st.stdev(pb) / math.sqrt(len(pb))
        lo, hi = A.interval(m, se, len(pb) - 1, KN_LEVEL)
        out.update(m=m, se=se, df=len(pb) - 1, lo=lo, hi=hi)
    return out


def comparisons(data: Data, whole: bool = False) -> list[dict]:
    """Every registered comparison, estimated, in the families' order: the known negative,
    the positive control, question 1 and question 2 (over the window, or whole responses)."""
    out = [{"family": "known negative", "arm": NEW[2], "arms": (NEW[2], NOSTREAM), "level": None,
            "est": known_negative(data)}]
    for x in SETTINGS:
        for lv in (MID, data.top):
            vals, gone = data.d(x, BASE, lv, whole)
            out.append({"family": "positive", "arm": x, "arms": (x,), "level": lv,
                        "est": estimate(vals, PC_LEVEL, gone)})
    for x in CANDIDATES:
        for lv in (MID, data.top):
            vals, gone = data.d(O1, x, lv, whole)
            out.append({"family": "question 1", "arm": x, "arms": (O1, x), "level": lv,
                        "est": estimate(vals, Q1_LEVEL, gone)})
    for lv in (MID, data.top):
        vals, gone = data.d(NEW[1], O1, lv, whole)
        out.append({"family": "question 2", "arm": NEW[1], "arms": (NEW[1], O1), "level": lv,
                    "est": estimate(vals, Q2_LEVEL, gone)})
    return out


def verdict(c: dict) -> str:
    e, f = c["est"], c["family"]
    if f == "known negative":
        return "holds" if e["lo"] > math.log(1 - EQUIV) and e["hi"] < math.log(1 + EQUIV) else "fails"
    if f == "positive":
        return ("faster; eligible" if e["lo"] > WORTH_IT else "faster; not eligible") if e["lo"] > 0 \
            else "not shown faster"
    if f == "question 1":
        return SHOWN if e["hi"] < NEAR_BEST else NOT_SHOWN
    if f == "question 2":
        return "faster" if e["lo"] > 0 else "slower" if e["hi"] < 0 else "not shown either way"
    raise ValueError(f)


def judge(comps: list[dict], failing: set, gated: bool) -> str:
    """Each comparison's verdict, or why it has none; returns the known negative's state:
    'holds', 'fails', 'not judged' or 'no verdicts'."""
    kn = comps[0]
    why = None
    if gated:
        why = "no verdicts in this run"
    elif any(a in failing for a in kn["arms"]):
        why = f"{', '.join(a for a in kn['arms'] if a in failing)} failing the crash rule"
    elif not kn["est"]["judged"] or kn["est"]["m"] is None:
        why = f"{len(kn['est']['blocks'])} blocks in which both depth-2 arms counted at every cell kept, not four"
    kn["judged"], kn["why"] = why is None, why
    kn["verdict"] = verdict(kn) if why is None else None
    state = "no verdicts" if gated else (kn["verdict"] or "not judged")
    for c in comps[1:]:
        why = None
        if gated:
            why = "no verdicts in this run"
        elif state != "holds":
            why = f"the known negative {'fails' if state == 'fails' else 'is not judged'}"
        elif any(a in failing for a in c["arms"]):
            why = f"{', '.join(a for a in c['arms'] if a in failing)} failing the crash rule"
        elif not c["est"]["judged"]:
            e = c["est"]
            why = (f"{len(e['docs'])} documents kept ({', '.join(e['gone']) or 'none'} left out, "
                   f"{', '.join(e['short']) or 'none'} short of blocks)")
        c["judged"], c["why"] = why is None, why
        c["verdict"] = verdict(c) if why is None else None
    return state


# ---- crashes ------------------------------------------------------------------------
def crash_counts_as(c: dict, arm: str) -> str | None:
    """Phase G's: the class from the kernel log; when it could not be read, O in an MTP arm and
    none (left out of the count) in the baseline."""
    return G.crash_counts_as(c, G.BASE if arm == BASE else arm)


def crash_rule(attempts: list[dict]) -> dict:
    """Per MTP arm: its own (D and O) crashes against the baseline's over the run, the prompt
    tokens each sent over all its attempts, and the one-sided exact binomial p of its share of
    the crashes against its share of the tokens (Phase G's rule)."""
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
        out[arm] = {"own": k, "base": kb, "tokens": t, "base_tokens": tb, "p": p,
                    "failing": p is not None and p < CRASH_P}
    return out


def p_crashes(attempts: list[dict], arm: str) -> tuple[int, int]:
    """(P crashes, attempts) of an arm over the run: what the README gives per attempt."""
    mine = [x for x in attempts if x["arm"] == arm]
    return sum(1 for x in mine if x["crash"] is not None and crash_counts_as(x["crash"], arm) == "P"), len(mine)


# ---- the decision -------------------------------------------------------------------
def by_key(comps: list[dict]) -> dict:
    return {(c["family"], c["arm"], c["level"]): c for c in comps}


def decision(comps: list[dict], failing: set, gated: bool, kn: str, top: int) -> dict:
    """The setting for requests of 65,536 tokens or more, by j2_predictions.setting: an arm,
    "none", or None (no decision: the old file at depth 1 stays), with question 1's own outcome,
    the unknowns, and why no decision was taken."""
    by = by_key(comps)
    g = gated or kn != "holds"
    pc_any = any(c["judged"] and c["verdict"].startswith("faster") for c in comps if c["family"] == "positive")
    shown, est, eligible = {}, {}, {}
    for x in CANDIDATES:
        for lv in (MID, top):
            c = by[("question 1", x, lv)]
            shown[(x, lv)] = (c["verdict"] == SHOWN) if c["judged"] else None
            est[(x, lv)] = math.exp(-c["est"]["m"]) if c["judged"] else None
    for x in SETTINGS:
        for lv in (MID, top):
            c = by[("positive", x, lv)]
            eligible[(x, lv)] = (c["est"]["lo"] > WORTH_IT) if c["judged"] else None
    # the levels are JP.LEVELS in the rule; at the fallback's top level they are read as its
    sh = {(x, JP.TOP if lv == top else lv): v for (x, lv), v in shown.items()}
    es = {(x, JP.TOP if lv == top else lv): v for (x, lv), v in est.items()}
    el = {(x, JP.TOP if lv == top else lv): v for (x, lv), v in eligible.items()}
    s = JP.setting(g, pc_any, set(failing), sh, es, el)
    # whether the unknowns leave more than one setting: `setting` gives "none" for that when the old
    # file at depth 1 fails the crash rule, as it does for a decision; read again with that arm's
    # failure put as its outcomes (nothing passes question 1, it is not eligible), it gives None
    open_ = not g and pc_any and NEW[2] not in failing and NOSTREAM not in failing
    if O1 in failing:
        sh2 = {key: False for key in sh}
        el2 = {**el, **{(O1, lv): False for lv in JP.LEVELS}}
        undecided = open_ and JP.setting(False, True, set(failing) - {O1}, sh2, es, el2) is None
    else:
        undecided = open_ and s is None
    unknown = sorted({lv for (x, lv), v in shown.items() if v is None and x not in failing and O1 not in failing}
                     | {lv for (x, lv), v in eligible.items() if v is None and x not in failing})
    passing = [x for x in CANDIDATES if x not in failing and O1 not in failing
               and all(shown[(x, lv)] for lv in (MID, top))]
    if gated:
        why = "no verdicts in this run"
    elif kn != "holds":
        why = f"the known negative {'fails' if kn == 'fails' else 'is not judged'}"
    elif NEW[2] in failing or NOSTREAM in failing:
        why = "a depth-2 arm of the new file fails the crash rule, so the known negative is not judged"
    elif not pc_any:
        why = "none of the three settings is shown faster than no speculation at either level"
    elif undecided:
        why = "the comparisons it needs are not all judged, and their outcomes give more than one setting"
    else:
        why = None
    if not undecided:
        unknown = []
    # each setting's eligibility over the two levels, as `setting` reads it: False when it fails the
    # crash rule or is not eligible at a level, True at both, None when a level is not judged
    elig = {}
    for x in SETTINGS:
        v = [eligible[(x, lv)] for lv in (MID, top)]
        elig[x] = False if x in failing or False in v else (True if all(v) else None)
    return {"setting": s, "why": why, "passing": passing, "unknown": unknown, "pc_any": pc_any, "elig": elig,
            "q1_open": sorted({lv for (x, lv), v in shown.items()
                               if v is None and x not in failing and O1 not in failing}),
            "chosen": JP.rule(sh, es) if len(passing) == 2 and None not in es.values() else
            (passing[0] if passing else O1)}


SETTING_NAME = {O1: "the old file at depth 1", NEW[2]: "the new file at depth 2", NEW[3]: "the new file at depth 3",
                "none": "no speculation"}


def readme(dec: dict, comps: list[dict], failing: set, attempts: list[dict], top: int, kn: str) -> list[str]:
    """The README's sentences, as "What follows" registers them."""
    by = by_key(comps)
    s = dec["setting"]
    out = []
    lead = "For one request at a time whose requests reach 65,536 tokens or more, thinking on, "
    passing, elig = dec["passing"], dec.get("elig") or {}
    moves = ("Every setting with thinking on and one request at a time runs on the new file; the old file stays on "
             "disk for thinking off and requests in flight, which keep the old file at depth 1 as Phase M decided.")

    # a candidate that failed the crash rule neither passed nor was eligible: said, not read as not judged
    cfail = "".join(f"; {SETTING_NAME[x]} failed the crash rule" for x in CANDIDATES if x in failing)

    def q1_path() -> str:
        """How question 1 ended, in words, for a setting not taken on its own pass."""
        if O1 in failing:
            return f"{O1} failed the crash rule, so question 1 compared nothing"
        if passing:
            names = " and ".join(SETTING_NAME[x] for x in passing)
            return f"{names} passed question 1 but {'was' if len(passing) == 1 else 'were'} not eligible" + cfail
        open_ = dec.get("q1_open") or []
        return ("question 1 did not show the old file at depth 1 more than 2 % slower than the new file at both "
                "levels at depth 2 or 3" + (" (not judged at " + " and ".join(f"{lv:,}" for lv in open_) + ")"
                                            if open_ else "") + cfail)
    if dec["why"] is not None:
        # no decision: the old file at depth 1 stays, or, failing the crash rule, no speculation until a rerun
        if O1 in failing:
            out.append(lead + f"no decision was taken ({dec['why']}), and with {O1} failing the crash rule these "
                       f"requests run without speculation until a registered rerun.")
        else:
            out.append(lead + f"the old file at depth 1 stays; the run gave no decision: {dec['why']}.")
        if kn == "fails":
            out.append("The next step is a registered revision that reads the arms without streaming, over whole "
                       "responses, Phase G's estimand.")
    elif s in CANDIDATES and s in passing:
        out.append(lead + f"the setting moves from the old file at depth 1 to {SETTING_NAME[s]}: the old file at "
                   f"depth 1 was shown more than 2 % slower than it at both levels. " + moves)
        if len(passing) == 2 and s == dec["chosen"]:
            out.append("Depths 2 and 3 both passed; the choice between them, Phase A's form on point estimates, "
                       "was not tested.")
        elif len(passing) == 2:
            out.append(f"Depths 2 and 3 both passed; Phase A's form chose {SETTING_NAME[dec['chosen']]}, which was "
                       f"not eligible, so the setting is the other.")
    elif s in CANDIDATES:
        why_not = [] if O1 in failing or elig.get(O1) else ["the old file at depth 1 was not eligible"]
        out.append(lead + f"the setting moves from the old file at depth 1 to {SETTING_NAME[s]} by eligibility: "
                   + "; ".join([q1_path(), *why_not]) + f"; {SETTING_NAME[s]} is the smaller eligible depth of the "
                   f"new file. " + moves)
    elif s == O1:
        if passing:
            out.append(lead + f"the old file at depth 1 stays: {q1_path()}, and the old file at depth 1 is eligible.")
        else:
            open_ = dec.get("q1_open") or []
            out.append(lead + "the old file at depth 1 stays: the new file was not shown more than 2 % faster at "
                       "both levels at depth 2 or 3" + (" (question 1 not judged at " + " and ".join(
                           f"{lv:,}" for lv in open_) + ")" if open_ else "") + cfail + ".")
    elif s == "none":
        bad = sorted(failing, key=ARMS.index)
        if O1 in failing:
            out.append(lead + f"these requests run without speculation: {O1} failed the crash rule and neither depth "
                       f"of the new file was eligible" + ("" if bad == [O1] else f" (failing it: {', '.join(bad)})")
                       + ".")
        else:
            out.append(lead + "these requests run without speculation: MTP was not shown more than 1 % faster on "
                       "prompts of this length on this host" + (f" ({', '.join(bad)} failed the crash rule)"
                                                                if bad else "") + ".")
    if dec["unknown"]:
        out.append("The setting was not measured at " + " and ".join(f"{lv:,}" for lv in dec["unknown"])
                   + " tokens, " + ("the level" if len(dec["unknown"]) == 1 else "the levels") + " not judged.")
    arm = s if s in SETTINGS else O1
    kp, np_ = p_crashes(attempts, arm)
    kb, nb = p_crashes(attempts, BASE)
    out.append(f"P crashes per attempt: {kp} of {np_} for {SETTING_NAME[arm]}, {kb} of {nb} without speculation.")
    if dec["why"] is None:
        # a decision taken: the run's verdicts stand, its clocks among its gates
        out.append(f"The setting was measured at stock clocks, at 65,536 tokens and at the top level the run was "
                   f"held to, {top:,}, with responses of up to 512 tokens; it rests on the decode rate alone, and "
                   f"Phase G found MTP, counting the prompt's time, took longer per generated token than no "
                   f"speculation at 65,536 and 113,664 tokens.")
    q2 = [by.get(("question 2", NEW[1], lv)) for lv in (MID, top)]
    if all(c and c["judged"] for c in q2):
        out.append("Question 2, beside the decision, changes nothing: the new file at depth 1 against the old at "
                   "depth 1 was " + " and ".join(f"{c['verdict']} at {c['level']:,}" for c in q2) + ".")
    else:
        out.append("Question 2, the new file at depth 1 against the old at depth 1, was not judged at both levels.")
    return out


# ---- predictions --------------------------------------------------------------------
P3 = re.compile(r"over no speculation, the old file at depth 1 (\S+) to (\S+) and (\S+) to (\S+); the new file at "
                r"depth 1 (\S+) to (\S+) and (\S+) to (\S+); the new file at depth 2 (\S+) to (\S+) and (\S+) to "
                r"(\S+); the new file at depth 3 (\S+) to (\S+) and (\S+) to (\S+) at 65,536 and 113,664; the old "
                r"file at depth 1 over the new at depth 2 (\S+) to (\S+) and (\S+) to (\S+), and over the new at "
                r"depth 3 (\S+) to (\S+) and (\S+) to (\S+); the new file at depth 1 over the old (\S+) to (\S+) "
                r"and (\S+) to (\S+)\.")
P5 = re.compile(r"The new file at depth 1 over the old rounds to (\S+) to (\S+) at each level")
P3_PAIRS = ((O1, BASE), (NEW[1], BASE), (NEW[2], BASE), (NEW[3], BASE), (O1, NEW[2]), (O1, NEW[3]), (NEW[1], O1))


def registered_ranges(text: str | None = None) -> dict:
    """{(arm, against, level index 0 or 1): (lo, hi)} of prediction 3, and {"p5": (lo, hi)},
    read from the predictions' list in Phase J's section; {} when it is not there once."""
    reg = HB.joined(phase_j_section(D.read_text(ROOT / "PREREGISTRATION.md") if text is None else text))
    m3, m5 = P3.findall(reg), P5.findall(reg)
    if len(m3) != 1 or len(m5) != 1:
        return {}
    v = [float(x) for x in m3[0]]
    out = {}
    for i, (a, b) in enumerate(P3_PAIRS):
        out[(a, b, 0)] = (v[4 * i], v[4 * i + 1])
        out[(a, b, 1)] = (v[4 * i + 2], v[4 * i + 3])
    out["p5"] = (float(m5[0][0]), float(m5[0][1]))
    return out


def point(data: Data, a: str, b: str, lv: int) -> dict:
    vals, gone = data.d(a, b, lv)
    return estimate(vals, PC_LEVEL, gone)


def predictions(data: Data, comps: list[dict], failing: set, gated: bool, kn: str, dec: dict,
                material: list[str], fallback: bool) -> list[tuple[str, str]]:
    """Each registered prediction scored at the run's top level: (statement, outcome). In a run
    without verdicts prediction 1 alone is scored, when the known negative was judged and the
    prompts, build and files are the registered ones; held to 105,472 tokens, predictions 3 and
    5 are scored at 65,536 alone."""
    by = by_key(comps)
    top = data.top
    rng = registered_ranges()
    levels = (MID,) if fallback else (MID, top)
    out = []
    kc = comps[0]
    e = kc["est"]
    if e["m"] is None or not e["judged"]:
        out.append(("1. the known negative holds", "not scored: the known negative is not judged"))
    elif gated and material:
        out.append(("1. the known negative holds", "not scored: the run's prompts, build or files are not the "
                    "registered ones"))
    elif any(a in failing for a in kc["arms"]):
        out.append(("1. the known negative holds", "not scored: an arm failing the crash rule"))
    else:
        holds = e["lo"] > math.log(1 - EQUIV) and e["hi"] < math.log(1 + EQUIV)
        out.append(("1. the known negative holds (90 % interval within 0.99 to 1.01)",
                    f"{'hit' if holds else 'miss'} ({math.exp(e['lo']):.4f} to {math.exp(e['hi']):.4f})"))
    if gated or kn != "holds":
        why = "no verdicts in this run" if gated else "the known negative does not hold, so no other verdict"
        for name in ("2. the three settings faster and eligible", "3. point estimates", "4. the rule gives the new "
                     "file at depth 2", "5. the new file at depth 1 over the old rounds to 0.99 to 1.00"):
            out.append((name, f"not scored: {why}"))
        return out
    cs = [by[("positive", x, lv)] for x in SETTINGS for lv in (MID, top)]
    if any(a in failing for c in cs for a in c["arms"]):
        out.append(("2. the three settings faster and eligible", "not scored: an arm failing the crash rule"))
    elif any(not c["judged"] for c in cs):
        out.append(("2. the three settings faster and eligible",
                    "not scored: " + "; ".join(c["why"] for c in cs if not c["judged"])))
    else:
        out.append(("2. the three settings faster and eligible at both levels",
                    "hit" if all(c["verdict"] == "faster; eligible" for c in cs) else "miss"))
    # 3: point estimates over the window, rounded to two decimals
    res, miss, why = [], False, None
    for a, b in P3_PAIRS:
        if a in failing or b in failing:
            why = "an arm failing the crash rule"
            break
        for i, lv in enumerate((MID, top)):
            if lv not in levels:
                continue
            est = point(data, a, b, lv)
            if not est["judged"] or est["m"] is None or (a, b, i) not in rng:
                why = f"{a} over {b} at {lv:,} not judged"
                break
            r = round(math.exp(est["m"]), 2)
            lo, hi = rng[(a, b, i)]
            res.append(f"{a} over {b} at {lv:,} {r:.2f}")
            miss |= not (lo <= r <= hi)
        if why:
            break
    out.append(("3. point estimates over the window in the registered ranges"
                + (" (at 65,536 alone)" if fallback else ""),
                f"not scored: {why}" if why else f"{'miss' if miss else 'hit'} ({'; '.join(res)})"))
    # 4: on the setting the rule gives at the levels the run has
    if NEW[2] in failing or O1 in failing:
        out.append(("4. the rule gives the new file at depth 2", "not scored: an arm failing the crash rule"))
    elif dec["setting"] is None:
        out.append(("4. the rule gives the new file at depth 2", f"not scored: no decision ({dec['why']})"))
    else:
        out.append(("4. the rule gives the new file at depth 2",
                    f"{'hit' if dec['setting'] == NEW[2] else 'miss'} ({SETTING_NAME.get(dec['setting'])})"))
    q2 = [by[("question 2", NEW[1], lv)] for lv in levels]
    if NEW[1] in failing or O1 in failing:
        out.append(("5. the new file at depth 1 over the old rounds to 0.99 to 1.00", "not scored: an arm failing "
                    "the crash rule"))
    elif any(not c["judged"] for c in q2) or "p5" not in rng:
        out.append(("5. the new file at depth 1 over the old rounds to 0.99 to 1.00", "not scored: not judged"))
    else:
        lo, hi = rng["p5"]
        rs = [round(math.exp(c["est"]["m"]), 2) for c in q2]
        out.append((f"5. the new file at depth 1 over the old rounds to {lo:.2f} to {hi:.2f} at each level"
                    + (" (at 65,536 alone)" if fallback else ""),
                    f"{'hit' if all(lo <= r <= hi for r in rs) else 'miss'} ({', '.join(f'{r:.2f}' for r in rs)})"))
    return out


# ---- sensitivity --------------------------------------------------------------------
def sensitivity(tab: dict, out: set, top: int, k: dict) -> dict:
    """The sensitivity readings, each a Data: every family over whole responses (`whole`), the
    windows ending at k - 16, and Phase G's other three; the cells and k of the main reading."""
    rep = {(a["doc"], a["level"]) for a in tab.values() if G.repeats_span(A.text(a["row"]))}
    return {
        "every family over whole responses": (Data(tab, out, top, k), True),
        f"windows ending at k - {END_GAP}": (Data(tab, out, top, k, gap=END_GAP), False),
        "without the cells holding a repetition loop": (Data(tab, out | rep, top, k), False),
        f"without requests sent within {WINDOW_S} s of their server becoming ready": (
            Data({x: a for x, a in tab.items() if not G.in_window(a)}, out, top, k), False),
        "without requests answered in a retry round": (
            Data({x: a for x, a in tab.items() if a["round"] == "sq1"}, out, top, k), False),
    }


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
    if not re.search(r"^git: [0-9a-f]{40} 0 modified tracked files$", env, re.M):
        why.append("env.txt does not record the run's commit with 0 modified tracked files")
    if not pc:
        why.append("env.txt records no passing control from a Phase J load pilot")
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
    rec = data["reg"].get("record")
    if not rec or not re.search(rf"^builds' record: {re.escape(HB.RECORD_REL)} sha256 {rec}; \d+ files of "
                                rf"{len(H.BUILDS)} builds, 0 differences$", env, re.M):
        why.append("env.txt does not record every file of both builds with its record's sha256")
        data["material"].append("the builds' files are not recorded as the record's")
    new = data["reg"]["files"].get("new")
    if new is None or not re.search(rf"^new model file: {re.escape(new[0])} sha256 {new[1]} \({new[2]} bytes\)$",
                                    env, re.M) or not re.search(r"^model check: checked: 4 files, 3 distinct", env, re.M):
        why.append("env.txt does not record the three model files hashed against their registered sha256")
        data["material"].append("the model files are not recorded as checked against the registration")
    lim = data.get("limits")
    want = f"J_CTX: {data['ctx']}  request limits: " + (",".join(f"{k}:{v}" for k, v in lim.items()) if lim else "?")
    if not re.search(rf"^{re.escape(want)}  prompts' manifest sha256: {data['reg']['manifest'].get(data['ctx'])}$",
                     env, re.M):
        why.append(f"env.txt does not record the run at J_CTX {data['ctx']} with the registered limits and manifest")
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
    where = "16 cells" if c["level"] is None else f"{c['level']:,}"
    what = f"{c['arms'][0]} against {c['arms'][1]}" if len(c["arms"]) == 2 else f"{c['arm']} against {BASE}"
    return (f"| {c['family']} | {what} | {where} | {ratio(e['m'])} | {ci} ({lvl}) | "
            f"{c['verdict'] if c['judged'] else 'not judged: ' + str(c['why'])} |")


def mean(xs):
    xs = [x for x in xs if x is not None]
    return st.mean(xs) if xs else None


def described(data: dict, tab: dict, out: set, comps: list[dict], gd: Data, k: dict,
              run_dir: Path | None = None) -> list[str]:
    """The items registered as described, not judged."""
    lines = []
    top = data["top"]
    lines.append("### k(p, L) and the arm that set it")
    lines.append("")
    gk, rows_g = {}, None
    try:
        rows_g = JP.load_g1()[0]
        gk = JP.k_of(rows_g, range(REPEATS)) if data["ctx"] == JP.CTX else {}
    except (SystemExit, Exception) as e:  # noqa: BLE001 - described, never judged
        lines.append(f"Phase G's lengths cannot be read: {e}")
    lines.append("| document | level | k | set by | Phase G's k | median length | k below 0.75 of it |")
    lines.append("|---|---|---|---|---|---|---|")
    for p in DOCS:
        for lv in (MID, top):
            kk = k.get((p, lv))
            ns = [a["row"]["predicted_n"] for (arm, _, t), a in tab.items() if arm in STREAMED
                  and t == G.tag_of(p, lv)]
            med = st.median(ns) if ns else None
            g = gk.get((p, lv))
            lines.append(f"| {p} | {lv:,} | {kk[0] if kk else '-'} | {', '.join(kk[1]) if kk else '-'} | "
                         f"{g if g is not None else '-'} | {med if med is not None else '-'} | "
                         f"{'yes' if kk and med and kk[0] < FAR * med else 'no'} |")
    late, untimed, unplaced = [], 0, 0
    for (arm, b, t), a in tab.items():
        if arm not in STREAMED:
            continue
        m = data["meta"].get(t) or {}
        kk = k.get((m.get("doc"), m.get("level")))
        s = a["row"].get("stream") or {}
        untimed += s.get("tokens_without_chunk") or 0
        if not kk:
            continue
        w = window_of(a["row"], kk[0])
        if not w["placed"]:
            unplaced += 1
        elif isinstance(w["late_by"], int) and w["late_by"] > DEPTH[arm]:
            late.append(f"{arm} block {b} {t} ({w['late_by']} past k)")
    lines += ["", f"Window ends placed more than the depth past token k: {len(late)}"
              + (f" ({'; '.join(late[:20])})" if late else "") + f". Windows not placed: {unplaced}. Tokens without a "
              f"chunk of their own, over the counted streamed requests: {untimed}.", ""]
    lines.append("### Comparisons described")
    lines.append("")
    for lv in (MID, top):
        vals, gone = gd.d(NEW[1], BASE, lv)
        e = estimate(vals, PC_LEVEL, gone)
        lines.append(f"- the new file at depth 1 against no speculation at {lv:,}: {ratio(e['m'])} "
                     f"({ratio(e['lo'])} to {ratio(e['hi'])}, 99.17 %)")
    for lv in (MID, top):
        ests = {}
        for n in (1, 2, 3):
            vals, gone = gd.d(NEW[n], BASE, lv)
            ests[n] = estimate(vals, PC_LEVEL, gone)
        ok = {n: math.exp(x["m"]) for n, x in ests.items() if x["m"] is not None}
        if len(ok) == 3:
            ref = max(ok, key=ok.get)
            ch = min(n for n in ok if ok[n] >= JP.NEAR * ok[ref])
            lines.append(f"- Phase A's rule among the new file's depths 1 to 3 at {lv:,}: depth {ch} (the highest, "
                         f"depth {ref}, at {ok[ref]:.4f})")
        else:
            lines.append(f"- Phase A's rule among the new file's depths 1 to 3 at {lv:,}: not estimated")
    for x, y in ((O1, NEW[1]), (NEW[2], NOSTREAM)):
        same = diff = 0
        for b in range(REPEATS):
            for t in data["order"]:
                a1, a2 = tab.get((x, b, t)), tab.get((y, b, t))
                if a1 and a2:
                    if A.text(a1["row"]) == A.text(a2["row"]):
                        same += 1
                    else:
                        diff += 1
        lines.append(f"- {x} and {y}: the same text in {same} of {same + diff} requests both counted")
    # this run's baseline and old file at depth 1 against Phase G's (another build and session)
    for arm, g in ((BASE, JP.G_BASE), (O1, JP.G_N1)):
        for lv in (MID, top):
            if rows_g is None or lv != JP.TOP and lv != MID:
                continue
            here = [gd.whole(arm, b, p, lv) for p in DOCS for b in range(REPEATS)]
            there = [D.rate(rows_g[(g, b, p, lv)]) for p in DOCS for b in range(REPEATS) if (g, b, p, lv) in rows_g]
            mh, mt = mean(here), mean(there)
            lines.append(f"- {arm} at {lv:,} over Phase G's {g}, whole responses: "
                         f"{math.exp(mh - mt):.4f}" if mh is not None and mt is not None else
                         f"- {arm} at {lv:,} over Phase G's {g}: not estimated")
    lines.append("")
    lines.append("### Acceptance by draft position (mean share of steps accepting k or more drafted tokens)")
    lines.append("")
    for arm in MTP:
        for lv in (MID, top):
            shares: list = []
            for (rnd, ar, b), rec in data["records"].items():
                if ar != arm:
                    continue
                for (inst, t), sh in GM.acceptance_by_position(rec).items():
                    a = tab.get((arm, b, t))
                    if a and a["round"] == rnd and a["instance"] == inst and (data["meta"].get(t) or {}).get("level") == lv:
                        shares.append(sh)
            n = DEPTH[arm]
            got = [mean(x[i] for x in shares if len(x) > i) for i in range(n)]
            lines.append(f"- {arm} at {lv:,}: " + (", ".join(f"{x:.3f}" if x is not None else "-" for x in got)
                                                   if shares else "no request's lines pair with it"))
    lines.append("")
    lines.append("### Clocks and power in decode windows")
    lines.append("")
    samples = D.telemetry(run_dir) if run_dir is not None else []
    if not samples:
        lines.append("- telemetry.csv is missing or unreadable")
    else:
        win = GM.windows(tab, data["records"])
        for arm in ARMS:
            for lv in (MID, top):
                dec = [x for key, (dw, _) in win.items() if tab[key]["arm"] == arm and tab[key]["level"] == lv
                       for x in GM.in_span(samples, *dw)]
                lines.append(f"- {arm} at {lv:,}: SM {D.fmt(mean(x['sm'] for x in dec), '.0f')} MHz, "
                             f"{D.fmt(mean(x['w'] for x in dec), '.0f')} W, power cap in "
                             f"{sum(x['cap'] for x in dec)} of {len(dec)} samples")
    lines.append("")
    lines.append("### Prompt processing time by arm and level (s, mean over counted requests)")
    lines.append("")
    for arm in ARMS:
        parts = []
        for lv in (MID, top):
            xs = [(a["row"].get("timings") or {}).get("prompt_ms") for (ar, _, t), a in tab.items()
                  if ar == arm and (data["meta"].get(t) or {}).get("level") == lv]
            mm = mean(xs)
            parts.append(f"{lv:,}: {mm / 1000:.1f}" if mm is not None else f"{lv:,}: -")
        lines.append(f"- {arm}: {'; '.join(parts)}")
    lines.append("")
    lines.append("### Tokens a step by level (counted requests, whole responses)")
    lines.append("")
    for arm in MTP:
        parts = []
        for lv in (MID, top):
            rows = [a["row"] for (ar, _, t), a in tab.items() if ar == arm
                    and (data["meta"].get(t) or {}).get("level") == lv]
            n = sum(r["predicted_n"] - 1 for r in rows)
            steps = D.steps_of(rows) if rows else 0
            parts.append(f"{lv:,}: {n / steps:.3f}" if steps > 0 else f"{lv:,}: -")
        lines.append(f"- {arm}: {'; '.join(parts)}")
    lines.append("")
    lines.append("### Crashes by arm and class, and every Xid line")
    lines.append("")
    for arm in ARMS:
        cls: dict = {}
        for x in data["attempts"]:
            if x["arm"] == arm and x["crash"] is not None:
                c = crash_counts_as(x["crash"], arm) or "unread"
                cls[c] = cls.get(c, 0) + 1
        lines.append(f"- {arm}: {', '.join(f'{k_} {v}' for k_, v in sorted(cls.items())) or 'none'}")
    xids = data.get("xids")
    lines.append(f"- Xid lines in the kernel log: {'not read' if xids is None else len(xids)}")
    for x in xids or []:
        lines.append(f"  - {x[3] if len(x) > 3 else x}")
    return lines


def decision_lines(dec: dict, failing: set) -> list[str]:
    """The report's lines of the decision: the setting, or no decision and what holds meanwhile, and the
    untested choice when it made the setting."""
    s = dec["setting"]
    if dec["why"] is None:
        out = [f"Setting for requests of 65,536 tokens or more: {SETTING_NAME.get(s, s)}."]
    else:
        stays = ("these requests run without speculation until a registered rerun, the old file at depth 1 failing "
                 "the crash rule" if O1 in failing else "the old file at depth 1 stays")
        out = [f"Setting for requests of 65,536 tokens or more: no decision ({dec['why']}); {stays}."]
    if len(dec["passing"]) == 2 and dec["why"] is None and s == dec["chosen"]:
        out.append("Both candidates pass; the choice between them is Phase A's form on point estimates, untested.")
    return out


def reading(run_dir: Path, data: dict) -> int:
    attempts = data["attempts"]
    tab = table(attempts)
    out = left_out(tab)
    top = data["top"]
    k = k_of(tab, (MID, top))
    gd = Data(tab, out, top, k)
    why = gates(run_dir, data)
    gated = bool(why)
    cr = crash_rule(attempts)
    failing = {a for a, v in cr.items() if v["failing"]}
    comps = comparisons(gd)
    kn = judge(comps, failing, gated)
    dec = decision(comps, failing, gated, kn, top)
    fallback = data["ctx"] == "106496"
    lines = [f"# Phase J report: {run_dir.name}", ""]
    if why:
        lines.append("No verdicts: " + "; ".join(why))
        lines.append("")
    lines.append(f"Context {data['ctx']}, levels 65,536 and {top:,}; limits "
                 f"{', '.join(f'{a:,}: {b} s' for a, b in (data['limits'] or {}).items())}.")
    lines.append("")
    lines.append("## Families")
    lines.append("")
    lines.append("| family | comparison | level | estimate | interval | verdict |")
    lines.append("|---|---|---|---|---|---|")
    lines += [row_of(c) for c in comps]
    lines.append("")
    lines.append("## Crash rule")
    lines.append("")
    for arm, v in cr.items():
        lines.append(f"- {arm}: {v['own']} own crashes on {v['tokens']:,} prompt tokens against the baseline's "
                     f"{v['base']} on {v['base_tokens']:,}; p {v['p'] if v['p'] is None else round(v['p'], 4)}"
                     f"{' (fails)' if v['failing'] else ''}")
    lines.append("")
    lines.append("## Decision")
    lines.append("")
    lines += decision_lines(dec, failing)
    lines.append("")
    lines.append("README:")
    lines.append("")
    lines += [f"> {x}" for x in readme(dec, comps, failing, attempts, top, kn)]
    lines.append("")
    lines.append("## Predictions")
    lines.append("")
    for name, res in predictions(gd, comps, failing, gated, kn, dec, data["material"], fallback):
        lines.append(f"- {name}: {res}")
    lines.append("")
    lines.append("## Sensitivity readings")
    lines.append("")
    for name, (sd, whole) in sensitivity(tab, out, top, k).items():
        if gated:
            lines.append(f"- {name}: no verdicts in this run")
            continue
        other = comparisons(sd, whole)
        if sd.gap:
            # registered for the positive control and questions 1 and 2: the known negative, over whole
            # responses, is the main reading's
            other[0] = dict(comps[0])
            name += " (the known negative is the main reading's)"
        judge(other, failing, gated)
        got = [(c, res) for c, res in G.compare(comps, other) if res != "same"]
        rev = [f"{c['family']} {c['arm']} at {c['level']}: {res}" for c, res in got]
        lines.append(f"- {name}: {'; '.join(rev) if rev else 'no verdict reversed'}")
    lines.append("")
    lines.append("## Described, not judged")
    lines.append("")
    lines += described(data, tab, out, comps, gd, k, run_dir)
    if data["notes"]:
        lines += ["", "## Notes", ""] + [f"- {x}" for x in data["notes"]]
    print("\n".join(lines))
    return 1 if why else 0


def main(argv: list[str]) -> int:
    if argv[:1] == ["--retries"]:
        if len(argv) != 3 or argv[1] not in ("1", "2"):
            print("usage: j_report.py --retries 1|2 RUN_DIR", file=sys.stderr)
            return 2
        for arm, b, tags in retries(Path(argv[2]), int(argv[1])):
            print(f"{arm} {b} {','.join(tags)}")
        return 0
    if len(argv) != 1:
        print("usage: j_report.py RUN_DIR | --retries N RUN_DIR", file=sys.stderr)
        return 2
    run_dir = Path(argv[0])
    return reading(run_dir, load(run_dir))


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
