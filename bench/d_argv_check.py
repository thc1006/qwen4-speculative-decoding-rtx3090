"""Before a Phase D run: every arm's server argv as the runner would start it,
against the argv analysis/d_report.py requires of a counted arm-run, and the
environment the runner gives its server against the one Phase F registers.

    python3 bench/d_argv_check.py ARM[,ARM...]
    python3 bench/d_argv_check.py --g1-ctx N ARM[,ARM...]
    python3 bench/d_argv_check.py --h1 ARM[,ARM...]
    python3 bench/d_argv_check.py --i1 ARM[,ARM...]
    python3 bench/d_argv_check.py --m1 ARM[,ARM...]
    python3 bench/d_argv_check.py --j1 N ARM[,ARM...]
    python3 bench/d_argv_check.py --k1 ARM[,ARM...]
    python3 bench/d_argv_check.py --n1 ARM[,ARM...]
    python3 bench/d_argv_check.py --p1 ARM[,ARM...]
    python3 bench/d_argv_check.py --q1 ARM[,ARM...]
    python3 bench/d_argv_check.py --r1 ARM[,ARM...]
    python3 bench/d_argv_check.py --s1 ARM[,ARM...]
    python3 bench/d_argv_check.py --v1 ARM[,ARM...]

With --g1-ctx (Phase G, run g1 and its load pilot) the argv required is the
report's with `-c N -ctk f16 -ctv f16` in place of `-c 16384 -ctk q8_0 -ctv
q8_0`, N one of 131072, 122880 and 114688, and no `-ub` or `-b` in any
spelling; every other run's is the report's, unchanged.

With --h1 (Phase H, run h1 and its load pilot) the argv required is the
report's, Phase A's, for the arm's base, with the arm's own binary: the #33778
build's llama-server for a name ending with `-` and that build's name
(`-pr33778`), the stock build's for any other, both as bench/h_builds.py reads
them from the record whose sha256 the driver gives the runner
(BENCH_BUILD_RECORD_SHA). A suffixed arm on the stock binary, or the reverse,
differs here.

With --i1 (Phase I's revision of 2026-12-12, run i1 and its load pilot) it is
--h1's check under BENCH_STREAM=on and BENCH_MODEL_SUFFIX, the arm's `-nostream`
and then its `-mtp1207` stripped first by analysis/d_report.py (`split_stream`,
`split_model`), never by the runner: every arm must start with its base arm's
argv on the #33778 build's binary, `-m` naming BENCH_ALT_MODEL, the depth-2 arm
whose requests are not streamed with the depth-2 arm's. Each arm's argv must
also be Phase H's argv of its arm at its depth on the #33778 build, at depths 3
and 4 Phase H's depth-2 argv, with only `-m` and `--spec-draft-n-max` changed
(bench/I_HARNESS.md, R5).

With --m1 (Phase M, run m1 and its load pilot) it is --h1's check under
BENCH_MODEL_SUFFIX, the arm's `-mtp1207` stripped first by analysis/d_report.py
(`split_model`), never by the runner: an arm ending with it must start with its
base arm's argv on the #33778 build's binary, `-m` naming BENCH_ALT_MODEL, and
every other arm with `-m` naming MODEL_TARGET.

With --j1 N (Phase J, run j1 and its load pilot, N 114688 or 106496) it is --g1-ctx
N's check of Phase G's argv on the #33778 build's binary, under BENCH_PROMPTS=longctx,
BENCH_STREAM=on and BENCH_MODEL_SUFFIX: each arm's `-nostream` and then its
`-mtp1207` stripped first by analysis/d_report.py, `-m` naming BENCH_ALT_MODEL for a
name with `-mtp1207` and MODEL_TARGET for the old file's arm, the depth-2 arm whose
requests are not streamed with the depth-2 arm's argv. Each MTP arm's argv must also
be Phase G's arm at its depth, at depth 3 Phase G's depth-2 argv with
`--spec-draft-n-max` 3, with `-m` its file and the #33778 binary (bench/J_HARNESS.md,
item 9).

With --k1 (Phase K, run k1 and its load pilot) it is --m1's check on the new file
alone: the arms must be analysis/d_report.py's RUNS["k1"] arms, every one ending
with `-mtp1207`, MODEL_TARGET and BENCH_ALT_MODEL naming the same file, and each
arm's argv must also be Phase H's argv of its arm at its depth on the #33778 build,
at depth 3 Phase H's depth-2 argv with `--spec-draft-n-max` 3, `-m` the new file,
as --i1 checks it (bench/K_HARNESS.md, item 1).

With --n1 (Phase N, run n1 and its load pilot) the arms must be
analysis/n_predictions.py's six, on bench/n_builds.py's one build under
BENCH_N_BUILD=on, BENCH_STREAM=on and the two model suffixes. Each arm's argv
must be the report's (`argv_of`), with `-m` its own model's file; its flags
after the binary, without `-m`, `--host` and `--port`, must be the argv Phase
N's section states under "Arms", read from the section: Phase I's Qwen4 argv,
at depth 2 the flags it adds, at depth 3 the same with `--spec-draft-n-max 3`,
and for a Qwen3.6 arm its Qwen4 counterpart's without
`-ot per_layer_token_embd=CPU`; and every flag must be one the build's
`llama-server --help` lists, as its record keeps them (bench/N_HARNESS.md,
items 1 and 2).

With --p1 (Phase P, run p1 and its load pilot) the arms must be
analysis/p_predictions.py's eight, under BENCH_P_RUN=on on Phase N's build and
Qwen4's file. Each arm's flags after the binary, without `-m`, `--host` and
`--port`, must be the argv Phase N's section states for its Qwen4 arm of the
same speculation (`registered_p_argv`): at N in flight `--parallel 1` becomes
`--parallel N -cb` and `-c 16384` becomes `-c 16384N`; a `-think0` arm's is its
thinking-on arm's. `-m` must be Qwen4's file, the binary the build's server,
and every flag one the build's `llama-server --help` lists (bench/P_HARNESS.md,
item 3).

With --q1 (Phase Q, run q1 and its load pilot) the arms must be the design's:
BENCH_Q_DESIGN's, else the one Phase Q's section registers (bench/q_plan.py
`design`), the eight arms or under 6x6 the fallback's six; with neither, either
set. BENCH_Q_RUN=on, on Phase N's build and Qwen4's file. Each arm's flags after the binary, without `-m`,
`--host` and `--port`, must be the argv Phase N's section states for its Qwen4
arm at the arm's depth (`registered_q_argv`): the baseline's, or depth 2's flags
with `--spec-draft-n-max` the depth, at depth 1 too; a `-prob` arm's with
`--spec-draft-sampling probabilistic` for `greedy`, and nothing else changed by
the sampling suffixes. `-m` must be Qwen4's file, the binary the build's server,
every flag one the build's `llama-server --help` lists, and the server's
environment beyond the runner's own empty, LLAMA_TRACE=1 alone in the load
pilot (bench/Q_HARNESS.md, item 3).

With --r1 (Phase R, run r1 and its load pilot) the arms must be
analysis/r_predictions.py's twelve, under BENCH_R_RUN=on with BENCH_P_RUN=on on
Phase N's build, MODEL_TARGET the old file and BENCH_ALT_MODEL the new one. Each
arm's flags after the binary, without `-m`, `--host` and `--port`, must be the
argv Phase R's section states (`registered_r_argv`): Phase P's for the baseline
and the depth-2 arm of its condition, and for both depth-1 arms the depth-2 arm's
with `--spec-draft-n-max 1`. `-m` must be the arm's file, the old file for an arm
of the old file and the new one for every other, at the paths bench/r_plan.py
reads from the section; an old-file arm's whole argv must be its new-file twin's
but for `-m`; the binary the build's server, every flag one the build's
`llama-server --help` lists, and the server's environment beyond the runner's own
empty.

With --s1 (Phase S, run s1 and its load pilot) the arms must be
analysis/s_predictions.py's sixteen, under BENCH_S_RUN=on with BENCH_P_RUN=on on
Phase N's build, MODEL_TARGET and BENCH_ALT_MODEL both the new file. Each arm's
flags after the binary, without `-m`, `--host` and `--port`, must be the argv
Phase S's section states (`registered_s_argv`): Phase P's for the baseline and
the depth-2 arm of its condition, and for its depth-1 and depth-3 arms the
depth-2 arm's with `--spec-draft-n-max` 1 or 3. `-m` must be the new file, at the
path bench/s_plan.py reads from the registration; the binary the build's server,
every flag one the build's `llama-server --help` lists, and the server's
environment beyond the runner's own empty.

With --v1 (Phase V, run v1 and its load pilot) the same as --s1 under
BENCH_V_RUN=on: the arms analysis/v_predictions.py's twenty, the flags those
Phase V's section states (`registered_v_argv`), and `-m` the new file at
bench/v_plan.py's path.

Run by bench/run_d.sh with its own environment, so the runner reads exactly
the settings the run will use; nothing is started. A difference here would
otherwise void every arm-run of the run, hours later.
"""
from __future__ import annotations

import importlib.util
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# Phase G's contexts, and the flags that would set a batch or ubatch size
G_CTXS = ("131072", "122880", "114688")
# Phase J's contexts: Phase G's last fallback, and the next step of 8,192 cells below it
J_CTXS = ("114688", "106496")
UB_FLAGS = ("-ub", "--ubatch-size", "-b", "--batch-size")


def g1_argv(want: list[str], ctx: str) -> list[str]:
    """The report's argv for an arm with Phase G's context and f16 target K/V."""
    out = list(want)
    for flag, old, new in (("-c", "16384", ctx), ("-ctk", "q8_0", "f16"), ("-ctv", "q8_0", "f16")):
        i = out.index(flag, out.index("-ngl"))      # the server's own flags, not taskset's -c
        if out[i + 1] != old:
            raise ValueError(f"the report's argv has {flag} {out[i + 1]}, not {old}")
        out[i + 1] = new
    return out


def h1_arm(arm: str, builds: dict, stock: str) -> tuple[str, str]:
    """(the arm's base name, its build) from the name alone: a name ending with
    `-<build>` for a build other than the stock one runs on that build."""
    for b in builds:
        if b != stock and arm.endswith(f"-{b}") and len(arm) > len(b) + 1:
            return arm[:-len(b) - 1], b
    return arm, stock


def phase_h_argv(D, man: dict, base: str, build: str, model: str) -> list[str]:
    """Phase I's revision: Phase H's argv of an arm at its depth on its build (Phase H ran
    depths 1 and 2; depths 3 and 4 take depth 2's), with `-m` naming the new file and
    `--spec-draft-n-max` the arm's depth; nothing else changed."""
    depth = D.depth(base) if D.is_mtp(base) else 0
    h_base = base if depth <= 2 else "spec-mtpe-n2"
    out = D.argv_of({**man, "target": model}, h_base + ("" if build == D.STOCK_BUILD else f"-{build}"))
    if depth > 2:
        i = out.index("--spec-draft-n-max")
        out[i + 1] = str(depth)
    return out


def phase_g_argv(D, man: dict, base: str, ctx: str) -> list[str]:
    """Phase J: Phase G's argv of an arm at its depth (Phase G ran depths 1 and 2; depth 3
    takes depth 2's) with `--spec-draft-n-max` the arm's depth, on the manifest's binary and
    model; nothing else changed."""
    depth = D.depth(base) if D.is_mtp(base) else 0
    out = g1_argv(D.argv_of(man, base if depth <= 2 else "spec-mtpe-n2"), ctx)
    if depth >= 3:
        out[out.index("--spec-draft-n-max") + 1] = str(depth)
    return out


def registered_n_argv(NP, text: str) -> dict:
    """{arm: its flags after the binary, without -m, --host and --port} as Phase N's section states
    them under "Arms": the Qwen4 baseline's argv, the flags depth 2 adds, depth 3 the same with
    `--spec-draft-n-max 3`, and a Qwen3.6 arm its Qwen4 counterpart's without NP.Q4_FLAG."""
    import re
    m = re.search(r"^## Phase N:.*?(?=^## |\Z)", text, re.M | re.S)
    sec = re.sub(r"\s+", " ", m.group(0)) if m else ""
    got = re.findall(r"Phase I's Qwen4 servers ran `(-t [^`]+)`, at depth 2 adding `(--spec-draft-n-max 2 [^`]+)`, "
                     r"and at depth 3 the same with `--spec-draft-n-max 3`", sec)
    if len(got) != 1:
        raise ValueError(f"Phase N's section states its servers' argv {len(got)} times, not once")
    base, add = got[0][0].split(), got[0][1].split()
    out = {}
    for model in NP.MODELS:
        for depth in (0, *NP.DEPTHS):
            argv = base + (NP.depth_argv(add, depth) if depth else [])
            out[NP.arm(model, depth)] = NP.qwen36_argv(argv) if model == "qwen36" else argv
    return out


def registered_p_argv(NP, PP, text: str) -> dict:
    """{arm: its flags after the binary, without -m, --host and --port} for Phase P's arms: Phase N's
    registered argv of its Qwen4 arm of the same speculation, at N in flight with `--parallel N -cb` for
    `--parallel 1` and `-c CTX*N` for `-c CTX` (Phase P's section, "The build, the file and the server")."""
    n = registered_n_argv(NP, text)
    out = {}
    for spec in (False, True):
        base = n[PP.MTP if spec else PP.BASE]
        for level in PP.LEVELS:
            argv = list(base)
            i, j = argv.index("--parallel"), argv.index("-c")
            if argv[i + 1] != "1" or argv[j + 1] != str(PP.CTX):
                raise ValueError(f"Phase N's argv runs --parallel {argv[i + 1]} and -c {argv[j + 1]}, not 1 and "
                                 f"{PP.CTX}")
            if level > 1:
                argv[j + 1] = str(PP.CTX * level)
                argv[i:i + 2] = ["--parallel", str(level), "-cb"]
            out[PP.arm(spec, level)] = argv
        out[PP.arm(spec, think=False)] = list(base)
    return out


def registered_r_argv(NP, PP, RP, text: str) -> dict:
    """{arm: its flags after the binary, without -m, --host and --port} for Phase R's twelve arms. The
    baseline and the depth-2 arm of each condition are Phase P's arms by name (`registered_p_argv`: Phase N's
    argv of its Qwen4 arm, at N in flight with `--parallel N -cb` and `-c CTX*N`); both depth-1 arms, the old
    file's and the new one's, run the depth-2 arm's with `--spec-draft-n-max 1`, its `--spec-draft-n-min 1`
    kept (Phase R's section, "The build, the files and the server")."""
    p = registered_p_argv(NP, PP, text)
    out = {}
    for cond in RP.CONDITIONS:
        one = NP.depth_argv(p[RP.arm("new2", cond)], 1)
        out[RP.arm("base", cond)] = p[RP.arm("base", cond)]
        out[RP.arm("old1", cond)] = one
        out[RP.arm("new1", cond)] = list(one)
        out[RP.arm("new2", cond)] = p[RP.arm("new2", cond)]
    return out


def registered_s_argv(NP, PP, S, text: str) -> dict:
    """{arm: its flags after the binary, without -m, --host and --port} for Phase S's sixteen arms: at each
    condition the baseline and the depth-2 arm are Phase P's arms by name (`registered_p_argv`), and depths 1
    and 3 run the depth-2 arm's with `--spec-draft-n-max` 1 or 3, its `--spec-draft-n-min 1` kept (Phase S's
    section, "The build, the file and the server")."""
    p = registered_p_argv(NP, PP, text)
    out = {}
    for c in S.CONDITIONS:
        out[S.arm(0, c)] = p[S.arm(0, c)]
        for d in S.DEPTHS:
            out[S.arm(d, c)] = NP.depth_argv(p[S.arm(2, c)], d)
    return out


def registered_v_argv(NP, PP, V, text: str) -> dict:
    """{arm: its flags after the binary, without -m, --host and --port} for Phase V's twenty arms: at two and at
    four in flight the baseline and the depth-2 arm are Phase P's arms by name (`registered_p_argv`), depths 1 and
    3 run the depth-2 arm's with `--spec-draft-n-max` 1 or 3, a -think0 arm runs its thinking-on arm's, since its
    requests alone turn thinking off, and each of the control's names the baseline's at four (Phase V's section,
    "The build, the file and the server" and "The control")."""
    p = registered_p_argv(NP, PP, text)
    out = {}
    for c in V.CONDITIONS:
        two = p[PP.arm(True, V.LEVEL[c])]
        out[V.arm(0, c)] = list(p[PP.arm(False, V.LEVEL[c])])
        for d in V.DEPTHS:
            out[V.arm(d, c)] = NP.depth_argv(two, d)
    for c in V.AA_CONDITIONS:
        for k in (1, 2):
            out[V.aa_arm(c, k)] = list(p[PP.arm(False, V.AA_LEVEL)])
    return out


def registered_q_argv(NP, QPL, text: str, arms) -> dict:
    """{arm: its flags after the binary, without -m, --host and --port} for Phase Q's arms: Phase N's
    registered argv of its Qwen4 baseline, or of depth 2 with `--spec-draft-n-max` the arm's depth
    (`registered_n_argv`); a `-prob` arm's with `--spec-draft-sampling probabilistic` for `greedy`."""
    n = registered_n_argv(NP, text)
    out = {}
    for arm in arms:
        q = QPL.arm_spec(arm)
        argv = NP.depth_argv(n[NP.arm("qwen4", 2)], q["depth"]) if q["depth"] else list(n[NP.arm("qwen4", 0)])
        if q["draft_sampling"] == "probabilistic":
            at = [i for i in range(len(argv) - 1) if argv[i] == "--spec-draft-sampling"]
            if len(at) != 1 or argv[at[0] + 1] != "greedy":
                raise ValueError("Phase N's argv does not hold `--spec-draft-sampling greedy` once")
            argv[at[0] + 1] = "probabilistic"
        out[arm] = argv
    return out


def main_q1(arms: list[str]) -> int:
    runner = _load(ROOT / "bench" / "retest_runner.py", "retest_runner")
    sys.path.insert(0, str(ROOT / "analysis"))
    sys.path.insert(0, str(ROOT / "bench"))
    import d_report as D  # noqa: E402
    import n_builds as NB  # noqa: E402
    import n_predictions as NP  # noqa: E402
    import q_plan as QPL  # noqa: E402
    # the design: the run's (BENCH_Q_DESIGN), else the section's where it is registered; with neither, the
    # eight arms or the fallback's six
    try:
        design = runner.Q_DESIGN or (QPL.design() if QPL.section() else None)
    except SystemExit as e:
        print(f"refused: {e}")
        return 1
    wants = [QPL.FALLBACK_ARMS] if design == "6x6" else [QPL.ARMS] if design else [QPL.ARMS, QPL.FALLBACK_ARMS]
    if not any(sorted(arms) == sorted(w) for w in wants):
        print(f"--q1 checks Phase Q's arms {' or '.join(str(list(w)) for w in wants)}, not {arms}")
        return 1
    if not (runner.Q_RUN and runner.N_BUILD and runner.RESUME and runner.STREAM and runner.PROMPT_SET_NAME == "h100"
            and runner.MODEL_SUFFIX == NP.SUFFIX4 and not runner.MODEL2_SUFFIX and runner.BIN_SUFFIX == NB.SUFFIX):
        print(f"--q1 checks Phase Q's environment: BENCH_Q_RUN=on, BENCH_N_BUILD=on, BENCH_RESUME=on, "
              f"BENCH_PROMPTS=h100, BENCH_STREAM=on, BENCH_BIN_SUFFIX={NB.SUFFIX}, BENCH_MODEL_SUFFIX={NP.SUFFIX4} and "
              f"no second model")
        return 1
    try:
        build = NB.read_record(runner.H_RECORD_SHA or None)
        registered = registered_q_argv(NP, QPL, (ROOT / NP.PREREG).read_text(encoding="utf-8"), arms)
    except (NB.RecordError, ValueError) as e:
        print(f"refused: {e}")
        return 1
    bad = 0
    for arm in arms:
        if runner.parse_arm(arm) is None:
            bad += 1
            print(f"{arm}: not an arm the runner knows")
            continue
        got = runner.arm_server_cmd(arm)
        i = got.index(build["server"]) + 1 if build["server"] in got else 0
        if not (i and got[i:i + 2] == ["-m", runner.TARGET] and runner.arm_target(arm) == runner.TARGET):
            bad += 1
            print(f"{arm}: the runner would start {got[:i + 2]}, not the build's server on Qwen4's file")
        flags, k = [], i
        while k < len(got):
            if got[k] in ("-m", "--host", "--port"):
                k += 2
                continue
            flags.append(got[k])
            k += 1
        if registered[arm] != flags:
            bad += 1
            print(f"{arm}: the runner would start, after its binary,\n  {flags}\nand Phase N's section states, "
                  f"for Phase Q's arm,\n  {registered[arm]}")
        named = [x for x in got[i:] if re.fullmatch(r"--?[A-Za-z][A-Za-z0-9-]*", x)]
        for p in NB.flag_problems(build, named):
            bad += 1
            print(f"{arm}: {p}")
        env = runner.arm_env_of(arm)
        want_env = {runner.TRACE_ENV: "1"} if runner.LOAD_PILOT else {}
        if env != want_env:
            bad += 1
            print(f"{arm}: its server would get {env} beyond the runner's environment, not {want_env}")
    if runner.PORT != D.PORT:
        bad += 1
        print(f"the runner's port is {runner.PORT}, the report's {D.PORT}")
    print(f"{len(arms)} arms, {bad} differences")
    return 1 if bad else 0


def main_p1(arms: list[str]) -> int:
    runner = _load(ROOT / "bench" / "retest_runner.py", "retest_runner")
    sys.path.insert(0, str(ROOT / "analysis"))
    sys.path.insert(0, str(ROOT / "bench"))
    import d_report as D  # noqa: E402
    import n_builds as NB  # noqa: E402
    import n_predictions as NP  # noqa: E402
    import p_predictions as PP  # noqa: E402
    if sorted(arms) != sorted(PP.ARMS):
        print(f"--p1 checks Phase P's eight arms {list(PP.ARMS)}, not {arms}")
        return 1
    if not (runner.P_RUN and runner.N_BUILD and runner.STREAM and runner.PROMPT_SET_NAME == "h100"
            and runner.MODEL_SUFFIX == NP.SUFFIX4 and not runner.MODEL2_SUFFIX and runner.BIN_SUFFIX == NB.SUFFIX):
        print(f"--p1 checks Phase P's environment: BENCH_P_RUN=on, BENCH_N_BUILD=on, BENCH_PROMPTS=h100, "
              f"BENCH_STREAM=on, BENCH_BIN_SUFFIX={NB.SUFFIX}, BENCH_MODEL_SUFFIX={NP.SUFFIX4} and no second model")
        return 1
    try:
        build = NB.read_record(runner.H_RECORD_SHA or None)
        registered = registered_p_argv(NP, PP, (ROOT / NP.PREREG).read_text(encoding="utf-8"))
    except (NB.RecordError, ValueError) as e:
        print(f"refused: {e}")
        return 1
    bad = 0
    for arm in arms:
        if runner.parse_arm(arm) is None:
            bad += 1
            print(f"{arm}: not an arm the runner knows")
            continue
        got = runner.arm_server_cmd(arm)
        # after the CPU pinning's prefix: the build's server, then `-m` Qwen4's file
        i = got.index(build["server"]) + 1 if build["server"] in got else 0
        if not i or got[i:i + 2] != ["-m", runner.TARGET] or runner.arm_target(arm) != runner.TARGET:
            bad += 1
            print(f"{arm}: the runner would start {got[:i + 2]}, not the build's server on Qwen4's file")
        flags, k = [], i
        while k < len(got):
            if got[k] in ("-m", "--host", "--port"):
                k += 2
                continue
            flags.append(got[k])
            k += 1
        if registered[arm] != flags:
            bad += 1
            print(f"{arm}: the runner would start, after its binary,\n  {flags}\nand Phase P's section states\n  "
                  f"{registered[arm]}")
        named = [x for x in got[i:] if re.fullmatch(r"--?[A-Za-z][A-Za-z0-9-]*", x)]
        for p in NB.flag_problems(build, named):
            bad += 1
            print(f"{arm}: {p}")
    if runner.PORT != D.PORT:
        bad += 1
        print(f"the runner's port is {runner.PORT}, the report's {D.PORT}")
    print(f"{len(arms)} arms, {bad} differences")
    return 1 if bad else 0


def twin_problems(RP, cmds: dict) -> list[str]:
    """Phase R: an old-file arm differs from its new-file twin in `-m` alone, so their whole argvs, the prefix
    before the binary, `--host` and `--port` included, are one without `-m`'s value."""
    def rest(cmd: list[str]) -> list[str]:
        i = cmd.index("-m")
        return cmd[:i + 1] + cmd[i + 2:]

    out = []
    for cond in RP.CONDITIONS:
        old, new = RP.arm("old1", cond), RP.arm("new1", cond)
        if old in cmds and new in cmds and rest(cmds[old]) != rest(cmds[new]):
            out.append(f"{old}: its argv differs from its new-file twin's beyond -m\n  {cmds[old]}\n  {cmds[new]}")
    return out


def main_r1(arms: list[str]) -> int:
    runner = _load(ROOT / "bench" / "retest_runner.py", "retest_runner")
    sys.path.insert(0, str(ROOT / "analysis"))
    sys.path.insert(0, str(ROOT / "bench"))
    import d_report as D  # noqa: E402
    import n_builds as NB  # noqa: E402
    import n_predictions as NP  # noqa: E402
    import p_predictions as PP  # noqa: E402
    import r_plan as RPL  # noqa: E402
    import r_predictions as RP  # noqa: E402
    if sorted(arms) != sorted(RP.ARMS):
        print(f"--r1 checks Phase R's twelve arms {list(RP.ARMS)}, not {arms}")
        return 1
    r_run = os.environ.get("BENCH_R_RUN", "").strip().lower() == "on"
    if not (r_run and runner.P_RUN and runner.N_BUILD and runner.STREAM and runner.PROMPT_SET_NAME == "h100"
            and runner.MODEL_SUFFIX == NP.SUFFIX4 and not runner.MODEL2_SUFFIX and runner.BIN_SUFFIX == NB.SUFFIX):
        print(f"--r1 checks Phase R's environment: BENCH_R_RUN=on, BENCH_P_RUN=on, BENCH_N_BUILD=on, "
              f"BENCH_PROMPTS=h100, BENCH_STREAM=on, BENCH_BIN_SUFFIX={NB.SUFFIX}, BENCH_MODEL_SUFFIX={NP.SUFFIX4} "
              f"and no second model")
        return 1
    try:
        build = NB.read_record(runner.H_RECORD_SHA or None)
        text = (ROOT / NP.PREREG).read_text(encoding="utf-8")
        registered = registered_r_argv(NP, PP, RP, text)
        old_file, new_file = RPL.model_paths(text)
    except (NB.RecordError, ValueError) as e:
        print(f"refused: {e}")
        return 1
    want_file = {RP.arm(k, c): str(ROOT / (old_file if k == "old1" else new_file))
                 for c in RP.CONDITIONS for k in RP.KEYS}
    bad = 0
    cmds = {}
    for arm in arms:
        if runner.parse_arm(arm) is None:
            bad += 1
            print(f"{arm}: not an arm the runner knows")
            continue
        got = cmds[arm] = runner.arm_server_cmd(arm)
        # after the CPU pinning's prefix: the build's server, then `-m` the arm's file
        i = got.index(build["server"]) + 1 if build["server"] in got else 0
        loads = runner.arm_target(arm)
        if not i or got[i:i + 2] != ["-m", loads] or os.path.realpath(loads) != os.path.realpath(want_file[arm]):
            bad += 1
            print(f"{arm}: the runner would start {got[:i + 2]}, not the build's server on {want_file[arm]}")
        flags, k = [], i
        while k < len(got):
            if got[k] in ("-m", "--host", "--port"):
                k += 2
                continue
            flags.append(got[k])
            k += 1
        if registered[arm] != flags:
            bad += 1
            print(f"{arm}: the runner would start, after its binary,\n  {flags}\nand Phase R's section states\n  "
                  f"{registered[arm]}")
        named = [x for x in got[i:] if re.fullmatch(r"--?[A-Za-z][A-Za-z0-9-]*", x)]
        for p in NB.flag_problems(build, named):
            bad += 1
            print(f"{arm}: {p}")
        env = runner.arm_env_of(arm)
        if env:
            bad += 1
            print(f"{arm}: its server would get {env} beyond the runner's environment, and Phase R's get nothing")
    if runner.PORT != D.PORT:
        bad += 1
        print(f"the runner's port is {runner.PORT}, the report's {D.PORT}")
    for p in twin_problems(RP, cmds):
        bad += 1
        print(p)
    print(f"{len(arms)} arms, {bad} differences")
    return 1 if bad else 0


def main_s1(arms: list[str], v: bool = False) -> int:
    """--s1, or with `v` --v1."""
    runner = _load(ROOT / "bench" / "retest_runner.py", "retest_runner")
    sys.path.insert(0, str(ROOT / "analysis"))
    sys.path.insert(0, str(ROOT / "bench"))
    import d_report as D  # noqa: E402
    import n_builds as NB  # noqa: E402
    import n_predictions as NP  # noqa: E402
    import p_predictions as PP  # noqa: E402
    if v:
        import v_plan as SPL  # noqa: E402
        import v_predictions as S  # noqa: E402
        mode, phase, words, names = "--v1", "V", "twenty", S.ARMS + S.AA_ARMS
    else:
        import s_plan as SPL  # noqa: E402
        import s_predictions as S  # noqa: E402
        mode, phase, words, names = "--s1", "S", "sixteen", S.ARMS
    if sorted(arms) != sorted(names):
        print(f"{mode} checks Phase {phase}'s {words} arms {list(names)}, not {arms}")
        return 1
    if not (runner.S_RUN and runner.P_RUN and runner.N_BUILD and runner.STREAM and runner.PROMPT_SET_NAME == "h100"
            and runner.MODEL_SUFFIX == NP.SUFFIX4 and not runner.MODEL2_SUFFIX and runner.BIN_SUFFIX == NB.SUFFIX
            and runner.V_RUN == v):
        print(f"{mode} checks Phase {phase}'s environment: {'BENCH_V_RUN=on, ' if v else ''}BENCH_S_RUN=on, "
              f"BENCH_P_RUN=on, BENCH_N_BUILD=on, BENCH_PROMPTS=h100, BENCH_STREAM=on, BENCH_BIN_SUFFIX={NB.SUFFIX}, "
              f"BENCH_MODEL_SUFFIX={NP.SUFFIX4} and no second model{'' if v else ', without BENCH_V_RUN'}")
        return 1
    try:
        build = NB.read_record(runner.H_RECORD_SHA or None)
        text = (ROOT / NP.PREREG).read_text(encoding="utf-8")
        registered = (registered_v_argv if v else registered_s_argv)(NP, PP, S, text)
        want_file = str(ROOT / SPL.model_path(text))
    except (NB.RecordError, SPL.Refused, ValueError) as e:
        print(f"refused: {e}")
        return 1
    bad = 0
    for arm in arms:
        if runner.parse_arm(arm) is None:
            bad += 1
            print(f"{arm}: not an arm the runner knows")
            continue
        got = runner.arm_server_cmd(arm)
        # after the CPU pinning's prefix: the build's server, then `-m` the new file
        i = got.index(build["server"]) + 1 if build["server"] in got else 0
        target = runner.arm_target(arm)
        if not i or got[i:i + 2] != ["-m", target] or os.path.realpath(target) != os.path.realpath(want_file):
            bad += 1
            print(f"{arm}: the runner would start {got[:i + 2]}, not the build's server on {want_file}")
        flags, k = [], i
        while k < len(got):
            if got[k] in ("-m", "--host", "--port"):
                k += 2
                continue
            flags.append(got[k])
            k += 1
        if registered[arm] != flags:
            bad += 1
            print(f"{arm}: the runner would start, after its binary,\n  {flags}\nand Phase {phase}'s section states"
                  f"\n  {registered[arm]}")
        named = [x for x in got[i:] if re.fullmatch(r"--?[A-Za-z][A-Za-z0-9-]*", x)]
        for p in NB.flag_problems(build, named):
            bad += 1
            print(f"{arm}: {p}")
        extra = runner.arm_env_of(arm)
        if extra:
            bad += 1
            print(f"{arm}: its server would get {extra} beyond the runner's environment, and Phase {phase}'s get "
                  f"nothing")
    if runner.PORT != D.PORT:
        bad += 1
        print(f"the runner's port is {runner.PORT}, the report's {D.PORT}")
    print(f"{len(arms)} arms, {bad} differences")
    return 1 if bad else 0


def main_n1(arms: list[str]) -> int:
    runner = _load(ROOT / "bench" / "retest_runner.py", "retest_runner")
    sys.path.insert(0, str(ROOT / "analysis"))
    sys.path.insert(0, str(ROOT / "bench"))
    import d_report as D  # noqa: E402
    import n_builds as NB  # noqa: E402
    import n_predictions as NP  # noqa: E402
    if sorted(arms) != sorted(NP.ARMS):
        print(f"--n1 checks Phase N's six arms {list(NP.ARMS)}, not {arms}")
        return 1
    if not (runner.N_BUILD and runner.STREAM and runner.PROMPT_SET_NAME == "h100"
            and runner.MODEL_SUFFIX == NP.SUFFIX4 and runner.MODEL2_SUFFIX == NP.SUFFIX36
            and runner.MODEL2_DROP == NP.Q4_FLAG and runner.BIN_SUFFIX == NB.SUFFIX):
        print(f"--n1 checks Phase N's environment: BENCH_N_BUILD=on, BENCH_PROMPTS=h100, BENCH_STREAM=on, "
              f"BENCH_BIN_SUFFIX={NB.SUFFIX}, BENCH_MODEL_SUFFIX={NP.SUFFIX4}, BENCH_MODEL2_SUFFIX={NP.SUFFIX36} and "
              f"BENCH_MODEL2_DROP={' '.join(NP.Q4_FLAG)!r}")
        return 1
    try:
        build = NB.read_record(runner.H_RECORD_SHA or None)
        registered = registered_n_argv(NP, (ROOT / NP.PREREG).read_text(encoding="utf-8"))
    except (NB.RecordError, ValueError) as e:
        print(f"refused: {e}")
        return 1
    man = {"server_bin": {NB.BUILD: build["server"]}, "target": runner.TARGET, "alt_target": runner.ALT_MODEL,
           "alt_target2": runner.ALT_MODEL2, "draft": None}
    bad = 0
    for arm in arms:
        if runner.parse_arm(arm) is None:
            bad += 1
            print(f"{arm}: not an arm the runner knows")
            continue
        got, want = runner.arm_server_cmd(arm), D.argv_of(man, arm)
        if got != want:
            bad += 1
            print(f"{arm}: the runner would start\n  {got}\nand the report requires\n  {want}")
        # after the binary, without -m, --host and --port: the argv the section states
        i = got.index(build["server"]) + 1 if build["server"] in got else 0
        flags, k = [], i
        while k < len(got):
            if got[k] in ("-m", "--host", "--port"):
                k += 2
                continue
            flags.append(got[k])
            k += 1
        if flags != registered[arm]:
            bad += 1
            print(f"{arm}: the runner would start, after its binary,\n  {flags}\nand Phase N's section states\n  "
                  f"{registered[arm]}")
        for p in NB.flag_problems(build, [x for x in got[i:] if re.fullmatch(r"--?[A-Za-z][A-Za-z0-9-]*", x)]):
            bad += 1
            print(f"{arm}: {p}")
    if runner.PORT != D.PORT:
        bad += 1
        print(f"the runner's port is {runner.PORT}, the report's {D.PORT}")
    print(f"{len(arms)} arms, {bad} differences")
    return 1 if bad else 0


def main(arms: list[str], g1_ctx: str | None = None, h1: bool = False, i1: bool = False,
         m1: bool = False, j1: bool = False, k1: bool = False) -> int:
    runner = _load(ROOT / "bench" / "retest_runner.py", "retest_runner")
    sys.path.insert(0, str(ROOT / "analysis"))
    import d_report as D  # noqa: E402
    man = {"server_bin": runner.SERVER, "target": runner.TARGET, "draft": runner.DRAFT or None}
    builds = stock = None
    if j1:
        if not (runner.J_LONG and runner.MODEL_SUFFIX == D.MODEL_SUFFIX
                and runner.NOSTREAM_SUFFIX == D.NOSTREAM_SUFFIX):
            print(f"--j1 checks Phase J's environment, BENCH_PROMPTS=longctx, BENCH_STREAM=on, BENCH_NOSTREAM_SUFFIX="
                  f"{D.NOSTREAM_SUFFIX} and BENCH_MODEL_SUFFIX={D.MODEL_SUFFIX}")
            return 1
        if runner.CTX != g1_ctx:
            print(f"--j1 {g1_ctx}: the runner's context is {runner.CTX}")
            return 1
        hb = _load(ROOT / "bench" / "h_builds.py", "h_builds")
        try:
            builds = hb.read_record(runner.H_RECORD_SHA or None)
        except hb.RecordError as e:
            print(f"bench/h_builds.py refuses the builds' record: {e}")
            return 1
        stock = hb.STOCK
    if k1:
        if sorted(arms) != sorted(D.RUNS["k1"]["arms"]):
            print(f"--k1 checks Phase K's four arms {D.RUNS['k1']['arms']}, not {arms}")
            return 1
        if not runner.MODEL_SUFFIX or os.path.realpath(runner.TARGET) != os.path.realpath(runner.ALT_MODEL):
            print("--k1 checks Phase K's environment: MODEL_TARGET and BENCH_ALT_MODEL both the new file")
            return 1
        m1 = True
    if m1:
        if not runner.MODEL_SUFFIX or runner.MODEL_SUFFIX != D.MODEL_SUFFIX:
            print(f"--m1 checks Phase M's environment, BENCH_MODEL_SUFFIX={D.MODEL_SUFFIX}")
            return 1
        h1 = True
    if i1:
        if not runner.STREAM or runner.MODEL_SUFFIX != D.MODEL_SUFFIX:
            print(f"--i1 checks Phase I's environment, BENCH_STREAM=on and BENCH_MODEL_SUFFIX={D.MODEL_SUFFIX}")
            return 1
        h1 = True
    if h1:
        if runner.PROMPT_SET_NAME != "h100":
            print(f"--h1 checks Phase H's environment, BENCH_PROMPTS=h100, not {runner.PROMPT_SET_NAME}")
            return 1
        hb = _load(ROOT / "bench" / "h_builds.py", "h_builds")
        try:
            builds = hb.read_record(runner.H_RECORD_SHA or None)
        except hb.RecordError as e:
            print(f"bench/h_builds.py refuses the builds' record: {e}")
            return 1
        stock = hb.STOCK
    bad = 0
    for arm in arms:
        base = arm
        # a name the runner does not resolve is no arm: a difference, not a KeyError
        if runner.parse_arm(arm) is None:
            bad += 1
            print(f"{arm}: not an arm the runner knows")
            continue
        if j1:
            # the binary from the record and the name, the file from the name, by the report's rule
            stem, new = D.split_model(D.split_stream(arm)[0])
            base, build = h1_arm(stem, builds, stock)
            man = {**man, "server_bin": builds[build]["server"], "target": runner.ALT_MODEL if new else runner.TARGET}
        if h1:
            # the binary from the record and the name, never from the runner's own choice; Phase I's
            # -nostream and -mtp1207 read by the report's rule, the file the name's
            stem, new = D.split_model(D.split_stream(arm)[0] if i1 else arm)
            base, build = h1_arm(stem if i1 else arm, builds, stock)
            man = {**man, "server_bin": builds[build]["server"]}
            if i1:
                man = {**man, "target": runner.ALT_MODEL if new else runner.TARGET}
            if m1:
                # Phase M: -mtp1207 by the report's rule, and the file it names
                stem, new = D.split_model(arm)
                base, build = h1_arm(stem, builds, stock)
                man = {**man, "server_bin": builds[build]["server"],
                       "target": runner.ALT_MODEL if new else runner.TARGET}
        got, want = runner.arm_server_cmd(arm), D.argv_of(man, base)
        if g1_ctx is not None:
            want = g1_argv(want, g1_ctx)
            ub = sorted({a.split("=", 1)[0] for a in got} & set(UB_FLAGS))
            if ub:
                bad += 1
                print(f"{arm}: the runner would start it with {', '.join(ub)}; Phase G runs at the default -ub and -b")
        if got != want:
            bad += 1
            print(f"{arm}: the runner would start\n  {got}\nand the report requires\n  {want}")
        if j1:
            g = phase_g_argv(D, man, base, g1_ctx)
            if got != g:
                bad += 1
                print(f"{arm}: the runner would start\n  {got}\nand Phase G's argv at its depth, -m its file, is\n  {g}")
        if i1 or k1:
            h = phase_h_argv(D, man, base, build, runner.ALT_MODEL)
            if got != h:
                bad += 1
                print(f"{arm}: the runner would start\n  {got}\nand Phase H's argv at its depth, -m the new "
                      f"file, is\n  {h}")
        # Phase F: the server's environment beyond the runner's own, its arm's
        got_env, want_env = runner.arm_env_of(arm), D.env_of(base)
        if got_env != want_env:
            bad += 1
            print(f"{arm}: the runner would give its server {got_env} and the report requires {want_env}")
    if runner.PORT != D.PORT:
        bad += 1
        print(f"the runner's port is {runner.PORT}, the report's {D.PORT}")
    print(f"{len(arms)} arms, {bad} differences")
    return 1 if bad else 0


if __name__ == "__main__":
    args = sys.argv[1:]
    ctx = None
    h1 = i1 = m1 = j1 = k1 = False
    if args[:1] == ["--n1"]:
        if len(args) != 2:
            sys.exit("usage: python3 bench/d_argv_check.py --n1 ARM[,ARM...]")
        sys.exit(main_n1([a for a in args[1].split(",") if a]))
    if args[:1] == ["--q1"]:
        if len(args) != 2:
            sys.exit("usage: python3 bench/d_argv_check.py --q1 ARM[,ARM...]")
        sys.exit(main_q1([a for a in args[1].split(",") if a]))
    if args[:1] == ["--p1"]:
        if len(args) != 2:
            sys.exit("usage: python3 bench/d_argv_check.py --p1 ARM[,ARM...]")
        sys.exit(main_p1([a for a in args[1].split(",") if a]))
    if args[:1] == ["--r1"]:
        if len(args) != 2:
            sys.exit("usage: python3 bench/d_argv_check.py --r1 ARM[,ARM...]")
        sys.exit(main_r1([a for a in args[1].split(",") if a]))
    if args[:1] == ["--s1"]:
        if len(args) != 2:
            sys.exit("usage: python3 bench/d_argv_check.py --s1 ARM[,ARM...]")
        sys.exit(main_s1([a for a in args[1].split(",") if a]))
    if args[:1] == ["--v1"]:
        if len(args) != 2:
            sys.exit("usage: python3 bench/d_argv_check.py --v1 ARM[,ARM...]")
        sys.exit(main_s1([a for a in args[1].split(",") if a], v=True))
    if args[:1] == ["--j1"]:
        if len(args) < 2 or args[1] not in J_CTXS:
            sys.exit(f"--j1 takes one of {', '.join(J_CTXS)}")
        ctx, j1, args = args[1], True, args[2:]
    elif args[:1] == ["--g1-ctx"]:
        if len(args) < 2 or args[1] not in G_CTXS:
            sys.exit(f"--g1-ctx takes one of {', '.join(G_CTXS)}")
        ctx, args = args[1], args[2:]
    elif args[:1] == ["--h1"]:
        h1, args = True, args[1:]
    elif args[:1] == ["--i1"]:
        i1, args = True, args[1:]
    elif args[:1] == ["--m1"]:
        m1, args = True, args[1:]
    elif args[:1] == ["--k1"]:
        k1, args = True, args[1:]
    if len(args) != 1:
        sys.exit("usage: python3 bench/d_argv_check.py [--g1-ctx N | --h1 | --i1 | --m1 | --j1 N | --k1] ARM[,ARM...]")
    sys.exit(main([a for a in args[0].split(",") if a], ctx, h1, i1, m1, j1, k1))
