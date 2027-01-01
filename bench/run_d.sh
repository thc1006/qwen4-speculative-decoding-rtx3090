#!/usr/bin/env bash
# Phase D: qwen3.6's speculation conditions, run on Qwen4, Phase E: truncating
# MTP drafts with p_min, and Phase F: CUDA graphs and truncated MTP drafts
# (PREREGISTRATION.md, Phase D, Phase E and Phase F).
#   D_RUN=d1 bash bench/run_d.sh            -> results/d1_<stamp>/sq1, retry_*, retry2_*
#   D_RUN=d2 / D_RUN=d3                     -> results/d2_<stamp>/..., results/d3_<stamp>/...
#   D_PILOT=load bash bench/run_d.sh        -> results/pilot/dload_<stamp>/{on,off}: the load
#        pilot, each new server configuration started and sent two requests, nothing kept
#        from which a decode rate could be derived
#   D_PILOT=load-e1 bash bench/run_d.sh     -> results/pilot/eload_<stamp>/e1: Phase E's load
#        pilot, its eight MTP arms; then python3 bench/e_control.py on it, the positive control
#   D_RUN=e1 bash bench/run_d.sh            -> results/e1_<stamp>/...: ten arms, ten blocks; it
#        refuses to start without a passing control from a load pilot of this commit
#        (the newest results/pilot/eload_*, or the one E_PILOT names)
#   D_PILOT=load-f1 bash bench/run_d.sh     -> results/pilot/fload_<stamp>/f1: Phase F's load
#        pilot, its ten arms at -lv 5 with the CUDA graph debug lines and the trace on;
#        then python3 bench/f_control.py on it, the positive control
#   D_RUN=f1 bash bench/run_d.sh            -> results/f1_<stamp>/...: ten arms, ten blocks; it
#        refuses to start without a passing control from a load pilot of this commit
#        (the newest results/pilot/fload_*, or the one F_PILOT names)
#   D_PILOT=load-g1 bash bench/run_d.sh     -> results/pilot/gload_<stamp>/g1: Phase G's load
#        pilot, its three arms sent BENCH_PILOT_SET=g1's seven long prompts with both clock
#        offsets at 0; then python3 bench/g_control.py on it, the positive control
#   D_RUN=g1 bash bench/run_d.sh            -> results/g1_<stamp>/...: three arms, six blocks,
#        two retry rounds by request, with both clock offsets at 0 for the whole invocation;
#        it refuses to start without a passing control from a load pilot of this commit,
#        or of an ancestor whose tree differs from this one's in PREREGISTRATION.md alone
#        (the newest results/pilot/gload_*, or the one G_PILOT names). G_CTX (default
#        131072) may be 122880 or 114688 once the fallback's addendum is registered.
#   D_PILOT=load-h1 bash bench/run_d.sh     -> results/pilot/hload_<stamp>/h1: Phase H's load
#        pilot, its six arms on the two builds sent the first two of bench/prompts/h_prompts.jsonl
#        with both clock offsets at 0; then python3 bench/h_control.py on it, the positive control
#   D_RUN=h1 bash bench/run_d.sh            -> results/h1_<stamp>/...: six arms on two builds, six
#        blocks, two retry rounds by request, with both clock offsets at 0 for the whole
#        invocation; it refuses to start without a passing control from a load pilot of this
#        commit, or of an ancestor whose tree differs from this one's in PREREGISTRATION.md alone
#        (the newest results/pilot/hload_*, or the one H_PILOT names)
#   D_PILOT=load-i1 bash bench/run_d.sh     -> results/pilot/iload_<stamp>/i1: Phase I's load
#        pilot as its revision of 2026-12-12 registers it, its six arms on the #33778 build and
#        the new model file, five of them streamed, sent the first two of
#        bench/prompts/h_prompts.jsonl at 2,048 tokens with both clock offsets at 0; then
#        python3 bench/i_control.py on it
#   D_RUN=i1 bash bench/run_d.sh            -> results/i1_<stamp>/...: six arms, six blocks, two
#        retry rounds by request, with both clock offsets at 0 for the whole invocation; it
#        refuses to start without a passing control from a load pilot of this commit, or of an
#        ancestor whose tree differs from this one's in PREREGISTRATION.md alone (the newest
#        results/pilot/iload_*, or the one I_PILOT names)
#   D_PILOT=load-m1 bash bench/run_d.sh     -> results/pilot/mload_<stamp>/m1: Phase M's load
#        pilot, its ten arms on the #33778 build, five on each model file, sent the first two of
#        bench/prompts/h_prompts.jsonl with both clock offsets at 0; then python3 bench/m_control.py
#        on it
#   D_RUN=m1 bash bench/run_d.sh            -> results/m1_<stamp>/...: ten arms, ten blocks, two
#        retry rounds by request, with both clock offsets at 0 for the whole invocation; it
#        refuses to start without a passing control from a load pilot of this commit, or of an
#        ancestor whose tree differs from this one's in PREREGISTRATION.md alone (the newest
#        results/pilot/mload_*, or the one M_PILOT names)
#   D_PILOT=load-j1 bash bench/run_d.sh     -> results/pilot/jload_<stamp>/j1: Phase J's load
#        pilot, its six arms on the #33778 build and the two model files, five of them
#        streamed, sent b1 at 65,536, b1 and c1 at the top level and b1 at 65,536 again, at
#        -c 114688 (or 106496 under an addendum's `J_FALLBACK=106496`) with both clock offsets
#        at 0; then python3 bench/j_control.py on it
#   D_RUN=j1 bash bench/run_d.sh            -> results/j1_<stamp>/...: six arms, six blocks, two
#        retry rounds by request, at the addendum's `J_CTX`, with both clock offsets at 0 for
#        the whole invocation; it refuses to start without a passing control from a load pilot
#        of this commit, or of an ancestor whose tree differs from this one's in
#        PREREGISTRATION.md alone (the newest results/pilot/jload_*, or the one J_PILOT names)
#   D_PILOT=load-k1 bash bench/run_d.sh     -> results/pilot/kload_<stamp>/k1_<W>: Phase K's load
#        pilot, its four arms on the new file at each of the five power limits in descending
#        order, the first two prompts each, with the energy sampler and the counter's marks;
#        it keeps counts and the checks' outcomes (k_mechanism.json), not the traces; then
#        python3 bench/k_control.py on it
#   D_RUN=k1 bash bench/run_d.sh            -> results/k1_<stamp>/...: four arms, 20 blocks of one
#        limit each (one runner invocation a block, the limit set and waited for before it, the
#        card settled after each change), a warm-up arm-run and two floor windows, two retry
#        rounds by request at each request's limit, with both clock offsets at 0 for the whole
#        invocation; it refuses to start without a passing control from a load pilot of this
#        commit, or of an ancestor whose tree differs from this one's in PREREGISTRATION.md alone
#        (the newest results/pilot/kload_*, or the one K_PILOT names). bench/K_HARNESS.md.
#   D_PILOT=load-r1 bash bench/run_d.sh     -> results/pilot/rload_<stamp>/r1: Phase R's load
#        pilot, its twelve arms once each, both depth-1 draft-model builds and both Qwen4 files,
#        with both clock offsets at 0; it refuses to start if bench/r_control.py --may-pilot
#        results/pilot does; then python3 bench/r_control.py on it, the positive control
#   D_RUN=r1 bash bench/run_d.sh            -> results/r1_<stamp>/...: the twelve arms, eight
#        sub-blocks of each condition, two retry rounds by whole arm-run, with both clock offsets
#        at 0; it refuses to start without a passing control from a load pilot of this commit, or
#        of an ancestor whose tree differs from this one's in PREREGISTRATION.md alone (the newest
#        results/pilot/rload_*; no other can be named). bench/R_HARNESS.md.
#   D_PILOT=load-s1 bash bench/run_d.sh     -> results/pilot/sload_<stamp>/s1: Phase S's load
#        pilot, its sixteen arms once each on the new file, sent Phase H's prompts and none of Phase
#        S's, with both clock offsets at 0; it refuses to start if bench/s_control.py --may-pilot
#        results/pilot does; then python3 bench/s_control.py on it, the positive control
#   D_RUN=s1 bash bench/run_d.sh            -> results/s1_<stamp>/...: the sixteen arms on Phase S's
#        prompts, four sub-blocks of each condition at one request in flight and eight at two and four,
#        two retry rounds by whole arm-run, with both clock offsets at 0; it refuses to start without a
#        passing control from a load pilot of this commit, or of an ancestor whose tree differs from
#        this one's in PREREGISTRATION.md alone (the newest results/pilot/sload_*; no other can be
#        named). bench/S_HARNESS.md.
#   D_PILOT=load-v1, then D_RUN=v1          -> the same as load-s1 and s1 for Phase V: its twenty arms at two and
#        four requests in flight, eight super-blocks, its own plan, prompts, control and report
#        (results/pilot/vload_<stamp>/v1 and results/v1_<stamp>). bench/V_HARNESS.md.
#   For g1, load-g1, h1, load-h1, i1, load-i1, m1, load-m1, j1, load-j1, k1 and load-k1 the driver sets both clock offsets to 0 once every check has
#   passed and puts them back on every way out but SIGKILL (bench/run_replay.sh's
#   --zero-offsets procedure, copied below); every other run never assigns them.
# Stop it with TERM; the cleanup stops the runner, its server and the samplers.
#
# One Williams square of eight arms, eight blocks, a run of bench/retest_runner.py;
# then each arm-run that crashed, did not count or did not run is run again in
# a run of its own, a baseline up to twice and any other arm once. After an
# arm-run that crashed the runner runs bench/gpu_state.sh --expect and stops the
# run if it fails; the driver checks it before and after the run too.
# llama-server runs pinned to vCPUs 0-7 with -t 8 and the n-gram table copied
# into process memory; the runner (the HTTP client) on vCPUs 8-10; the 1 s GPU
# sampler and a 5 s host sampler on vCPU 11. Nothing else runs on the host;
# the host's processes are recorded at the start and at the end.
set -uo pipefail
cd "$(dirname "$0")/.."
ROOT=$(pwd)
SERVER=$ROOT/llama.cpp/build/bin/llama-server
PIN=a274a3948
M=$ROOT/models/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
M2=${M/00001-of-00002/00002-of-00002}
DRAFT=$ROOT/models/drafter/Qwen3.5-0.8B-Q8_0.gguf
# the drafter's pinned hash and size, from the script that fetched it
DRAFT_SHA=$(sed -n 's/^SHA256=//p' bench/fetch_drafter.sh)
DRAFT_BYTES=$(sed -n 's/^SIZE=//p' bench/fetch_drafter.sh)
STAMP=$(date +%Y%m%d_%H%M%S)
PILOT=${D_PILOT:-0}
RUN=${D_RUN:-}
case $PILOT in 0|load|load-e1|load-f1) ;; load-g1|load-h1|load-i1) ;; load-m1|load-j1|load-k1) ;; load-n1|load-p1|load-q1) ;; load-r1|load-s1) ;; load-v1) ;;
  *) echo "REFUSED: D_PILOT=$PILOT is not 0, load, load-e1 or load-f1, nor load-g1, load-h1, load-i1, load-m1, load-j1, load-k1, load-n1, load-p1 or load-q1, nor load-r1 or load-s1, nor load-v1" >&2; exit 2 ;; esac
# The registered runs: arms, seed, blocks, and what the whole invocation sets.
RUN_ENV=()
REPEATS=8
case $RUN in
  d1) SEED=20261209
      ARMS=baseline,baseline-b,spec-mtpe-n7,spec-mtpe-n8,ngram-cache,ngram-mod-n24,ngram-map-k4v-m8,spec-ext-n4
      RUN_ENV=(MODEL_DRAFT="$DRAFT") ;;
  d2) SEED=20261210
      ARMS=baseline,spec-mtpe-n1,spec-mtpe-n2,spec-mtpe-n4,baseline-cap,spec-mtpe-n1-cap,spec-mtpe-n2-cap,spec-mtpe-n4-cap
      RUN_ENV=(BENCH_THINK=off BENCH_HARDCAP_SUFFIX=-cap) ;;
  d3) SEED=20261211
      ARMS=baseline,baseline-c4,baseline-c8,spec-mtpe-n2,spec-mtpe-n2-c4,spec-mtpe-n2-c8,spec-mtpe-n1,spec-mtpe-n1-c8 ;;
  e1) SEED=20261213
      ARMS=baseline,baseline-b,spec-mtpe-n1,spec-mtpe-n2,spec-mtpe-n2-p30,spec-mtpe-n4-p30,spec-mtpe-n8-p30,spec-mtpe-n2-p75,spec-mtpe-n4-p75,spec-mtpe-n8-p75
      REPEATS=10 ;;
  f1) SEED=20261214
      ARMS=baseline,spec-mtpe-n1,spec-mtpe-n2,spec-mtpe-n2-p30,baseline-g0,spec-mtpe-n1-g0,spec-mtpe-n2-g0,spec-mtpe-n2-p30-g0,spec-mtpe-n2-r0,spec-mtpe-n2-p30-r0
      REPEATS=10 ;;
  g1) SEED=20261215
      ARMS=baseline,spec-mtpe-n1,spec-mtpe-n2
      REPEATS=6 ;;
  h1) SEED=20261216
      ARMS=baseline,spec-mtpe-n1,spec-mtpe-n2,baseline-pr33778,spec-mtpe-n1-pr33778,spec-mtpe-n2-pr33778
      REPEATS=6 ;;
  i1) SEED=20261222
      ARMS=baseline-pr33778-mtp1207,spec-mtpe-n1-pr33778-mtp1207,spec-mtpe-n2-pr33778-mtp1207,spec-mtpe-n3-pr33778-mtp1207,spec-mtpe-n4-pr33778-mtp1207,spec-mtpe-n2-pr33778-mtp1207-nostream
      REPEATS=6 ;;
  m1) SEED=20261220
      ARMS=baseline-pr33778,spec-mtpe-n1-pr33778,spec-mtpe-n2-pr33778,spec-mtpe-n3-pr33778,baseline-pr33778-mtp1207,spec-mtpe-n1-pr33778-mtp1207,spec-mtpe-n2-pr33778-mtp1207,spec-mtpe-n3-pr33778-mtp1207,spec-mtpe-n4-pr33778-mtp1207,spec-mtpe-n5-pr33778-mtp1207
      REPEATS=10 ;;
  j1) SEED=20261223
      ARMS=baseline-pr33778-mtp1207,spec-mtpe-n1-pr33778,spec-mtpe-n1-pr33778-mtp1207,spec-mtpe-n2-pr33778-mtp1207,spec-mtpe-n3-pr33778-mtp1207,spec-mtpe-n2-pr33778-mtp1207-nostream
      REPEATS=6 ;;
  # Phase K: one block a runner invocation, so no square of the runner's; the seed, the arms and
  # the blocks are held to analysis/k2_predictions.py's by bench/k_plan.py below
  k1) SEED=20261224
      ARMS=baseline-pr33778-mtp1207,spec-mtpe-n1-pr33778-mtp1207,spec-mtpe-n2-pr33778-mtp1207,spec-mtpe-n3-pr33778-mtp1207
      REPEATS=20 ;;
  # Phase N: one 6 x 6 Williams square over two model families on one upstream build; the seed, the
  # arms and the blocks are held to analysis/n_predictions.py's by bench/n_plan.py below
  n1) SEED=20261225
      ARMS=baseline-u4897f07-qwen36,spec-mtpe-n2-u4897f07-qwen36,spec-mtpe-n3-u4897f07-qwen36,baseline-u4897f07-mtp1207,spec-mtpe-n2-u4897f07-mtp1207,spec-mtpe-n3-u4897f07-mtp1207
      REPEATS=6 ;;
  # Phase P: one 8 x 8 Williams square over Phase N's two Qwen4 arms at one, two and four requests
  # in flight and with thinking off; the seed, the arms and the blocks are held to
  # analysis/p_predictions.py's by bench/p_plan.py below
  p1) SEED=20261228
      ARMS=baseline-u4897f07-mtp1207,spec-mtpe-n2-u4897f07-mtp1207,baseline-u4897f07-mtp1207-think0,spec-mtpe-n2-u4897f07-mtp1207-think0,baseline-u4897f07-mtp1207-c2,spec-mtpe-n2-u4897f07-mtp1207-c2,baseline-u4897f07-mtp1207-c4,spec-mtpe-n2-u4897f07-mtp1207-c4
      REPEATS=8 ;;
  # Phase Q: one Williams square over eight arms at the file's default sampling and one at Phase N's, on Phase
  # N's build and Qwen4's file; the seed and the arms are held to analysis/q_predictions.py's by bench/q_plan.py
  # below, and the design (8 x 8, the square's first six rows, or the six arms of the fallback) is the one
  # Phase Q's section registers
  q1) SEED=20261230
      ARMS=baseline-u4897f07-mtp1207-t1,baseline-u4897f07-mtp1207-t1-s43,spec-mtpe-n1-u4897f07-mtp1207-t1,spec-mtpe-n2-u4897f07-mtp1207-t1,spec-mtpe-n3-u4897f07-mtp1207-t1,spec-mtpe-n2-u4897f07-mtp1207-t1-prob,spec-mtpe-n3-u4897f07-mtp1207-t1-prob,spec-mtpe-n2-u4897f07-mtp1207
      REPEATS=8 ;;
  # Phase R: the earlier Qwen4 file against the new one, with and without MTP, on Phase N's build, at one,
  # two and four requests in flight and with thinking off; the seed is taken from analysis/r_predictions.py
  # and the arms and the sub-blocks held to its, both through bench/r_plan.py below (bench/R_HARNESS.md)
  r1) ARMS=baseline-u4897f07-mtp1207-think0,spec-mtpe-n1-u4897f07-think0,spec-mtpe-n1-u4897f07-mtp1207-think0,spec-mtpe-n2-u4897f07-mtp1207-think0,baseline-u4897f07-mtp1207-c2,spec-mtpe-n1-u4897f07-c2,spec-mtpe-n1-u4897f07-mtp1207-c2,spec-mtpe-n2-u4897f07-mtp1207-c2,baseline-u4897f07-mtp1207-c4,spec-mtpe-n1-u4897f07-c4,spec-mtpe-n1-u4897f07-mtp1207-c4,spec-mtpe-n2-u4897f07-mtp1207-c4
      REPEATS=8 ;;
  # Phase S: Phase R's build and the new Qwen4 file, depths 0 to 3 with thinking on and off at one request in
  # flight and with thinking on at two and four, on Phase S's prompts; the seed is taken from
  # analysis/s_predictions.py and the arms and the super-blocks held to its, both through bench/s_plan.py below
  # (bench/S_HARNESS.md)
  # Phase V: Phase S's harness at two and four requests in flight, thinking on and off, and the control's two
  # names; the seed is taken from analysis/v_predictions.py and the arms and the super-blocks held to its, both
  # through bench/v_plan.py below (bench/V_HARNESS.md)
  v1) ARMS=baseline-u4897f07-mtp1207-c2,spec-mtpe-n1-u4897f07-mtp1207-c2,spec-mtpe-n2-u4897f07-mtp1207-c2,spec-mtpe-n3-u4897f07-mtp1207-c2,baseline-u4897f07-mtp1207-c4,spec-mtpe-n1-u4897f07-mtp1207-c4,spec-mtpe-n2-u4897f07-mtp1207-c4,spec-mtpe-n3-u4897f07-mtp1207-c4,baseline-u4897f07-mtp1207-think0-c2,spec-mtpe-n1-u4897f07-mtp1207-think0-c2,spec-mtpe-n2-u4897f07-mtp1207-think0-c2,spec-mtpe-n3-u4897f07-mtp1207-think0-c2,baseline-u4897f07-mtp1207-think0-c4,spec-mtpe-n1-u4897f07-mtp1207-think0-c4,spec-mtpe-n2-u4897f07-mtp1207-think0-c4,spec-mtpe-n3-u4897f07-mtp1207-think0-c4,baseline-u4897f07-mtp1207-aa1-c4,baseline-u4897f07-mtp1207-aa2-c4,baseline-u4897f07-mtp1207-aa1-think0-c4,baseline-u4897f07-mtp1207-aa2-think0-c4
      REPEATS=8 ;;
  s1) ARMS=baseline-u4897f07-mtp1207,spec-mtpe-n1-u4897f07-mtp1207,spec-mtpe-n2-u4897f07-mtp1207,spec-mtpe-n3-u4897f07-mtp1207,baseline-u4897f07-mtp1207-think0,spec-mtpe-n1-u4897f07-mtp1207-think0,spec-mtpe-n2-u4897f07-mtp1207-think0,spec-mtpe-n3-u4897f07-mtp1207-think0,baseline-u4897f07-mtp1207-c2,spec-mtpe-n1-u4897f07-mtp1207-c2,spec-mtpe-n2-u4897f07-mtp1207-c2,spec-mtpe-n3-u4897f07-mtp1207-c2,baseline-u4897f07-mtp1207-c4,spec-mtpe-n1-u4897f07-mtp1207-c4,spec-mtpe-n2-u4897f07-mtp1207-c4,spec-mtpe-n3-u4897f07-mtp1207-c4
      REPEATS=8 ;;
  "") [ "$PILOT" != 0 ] || { echo "REFUSED: set D_RUN to d1, d2, d3, e1, f1, g1, h1, i1, m1, j1, k1, n1, p1 or q1, or r1 or s1, or v1" >&2; exit 2; } ;;
  *) echo "REFUSED: D_RUN=$RUN is not d1, d2, d3, e1 or f1, nor g1, h1, i1, m1, j1, k1, n1, p1 or q1, nor r1 or s1, nor v1" >&2; exit 2 ;;
esac
# Phase G's load pilot: its three arms
LOAD_G1=baseline,spec-mtpe-n1,spec-mtpe-n2
# Phase H's load pilot: its six arms, h1's
LOAD_H1=baseline,spec-mtpe-n1,spec-mtpe-n2,baseline-pr33778,spec-mtpe-n1-pr33778,spec-mtpe-n2-pr33778
# Phase I's load pilot: its six arms, i1's (the revision of 2026-12-12)
LOAD_I1=baseline-pr33778-mtp1207,spec-mtpe-n1-pr33778-mtp1207,spec-mtpe-n2-pr33778-mtp1207,spec-mtpe-n3-pr33778-mtp1207,spec-mtpe-n4-pr33778-mtp1207,spec-mtpe-n2-pr33778-mtp1207-nostream
# Phase J's load pilot: its six arms, j1's
LOAD_J1=baseline-pr33778-mtp1207,spec-mtpe-n1-pr33778,spec-mtpe-n1-pr33778-mtp1207,spec-mtpe-n2-pr33778-mtp1207,spec-mtpe-n3-pr33778-mtp1207,spec-mtpe-n2-pr33778-mtp1207-nostream
# Phase M's load pilot: its ten arms, m1's
LOAD_M1=baseline-pr33778,spec-mtpe-n1-pr33778,spec-mtpe-n2-pr33778,spec-mtpe-n3-pr33778,baseline-pr33778-mtp1207,spec-mtpe-n1-pr33778-mtp1207,spec-mtpe-n2-pr33778-mtp1207,spec-mtpe-n3-pr33778-mtp1207,spec-mtpe-n4-pr33778-mtp1207,spec-mtpe-n5-pr33778-mtp1207
# Phase G (g1 and load-g1): the long prompts at G_CTX, f16 K/V, request-level
# resume and the per-level limits, and both clock offsets at 0 for the whole
# invocation. The manifest's sha256 and the limits are read from
# PREREGISTRATION.md, never from the environment.
ZERO=0
if [ "$RUN" = g1 ] || [ "$PILOT" = load-g1 ]; then
  ZERO=1
  G_CTX=${G_CTX:-131072}
  REG=$(tr '\n' ' ' < PREREGISTRATION.md | sed 's/  */ /g')
  case $G_CTX in
    131072) G_TOP=130048
            # "their manifest is: `bench/g_prompts_manifest.json`, sha256 `<hex>`" (Phase G, "Material")
            GMAN_SHA=$(echo "$REG" | grep -oE '`bench/g_prompts_manifest\.json`, sha256 `[0-9a-f]{64}`' \
              | grep -oE '[0-9a-f]{64}' | sort -u) ;;
    122880|114688)
            [ "$G_CTX" = 122880 ] && G_TOP=121856 || G_TOP=113664
            # the fallback's dated addendum: one line naming `-c G_CTX` and the new manifest's sha256
            GMAN_SHA=$(grep -E "\`-c $G_CTX\`.*\`[0-9a-f]{64}\`" PREREGISTRATION.md | grep -oE '[0-9a-f]{64}' | sort -u)
            [ -n "$GMAN_SHA" ] || { echo "REFUSED: G_CTX=$G_CTX needs the fallback's addendum in PREREGISTRATION.md (a line naming \`-c $G_CTX\` and the new manifest's sha256)" >&2; exit 2; } ;;
    *) echo "REFUSED: G_CTX=$G_CTX is not 131072, 122880 or 114688" >&2; exit 2 ;;
  esac
  [ "$(echo "$GMAN_SHA" | grep -c .)" = 1 ] \
    || { echo "REFUSED: PREREGISTRATION.md does not give one sha256 for the prompts' manifest at -c $G_CTX ('$GMAN_SHA')" >&2; exit 2; }
  # "a hang: 120 s at 1,024 and 16,384, 180 s at 65,536, 300 s at the top level" (Phase G, "Hang"),
  # or the limits the pilot's addendum registers as `BENCH_REQUEST_LIMITS=1024:S,16384:S,65536:S,TOP:S`,
  # the last such line; both read from Phase G's section alone, from its `## Phase G:` heading to the
  # next `## ` heading, its addenda (its `### ` parts) included (bench/G_HARNESS.md, bench/run_d.sh's item 1);
  # analysis/g_report.py's phase_g_section() cuts the section by the same rule, and a test holds them together
  GSEC=$(awk '/^## Phase G:/ {on = 1; print; next} on && /^## / {exit} on' PREREGISTRATION.md)
  [ -n "$GSEC" ] || { echo "REFUSED: PREREGISTRATION.md has no \`## Phase G:\` section" >&2; exit 2; }
  GREG=$(echo "$GSEC" | tr '\n' ' ' | sed 's/  */ /g')
  n_named=$(echo "$GREG" | grep -oE 'BENCH_REQUEST_LIMITS' | wc -l)
  n_lines=$(echo "$GREG" | grep -oE '`BENCH_REQUEST_LIMITS=[0-9:,]+`' | wc -l)
  [ "$n_named" = "$n_lines" ] \
    || { echo "REFUSED: Phase G's section names BENCH_REQUEST_LIMITS $n_named times, $n_lines of them as a backticked \`BENCH_REQUEST_LIMITS=1024:S,16384:S,65536:S,$G_TOP:S\`, the one form read" >&2; exit 2; }
  G_LIMITS=$(echo "$GREG" | grep -oE '`BENCH_REQUEST_LIMITS=[0-9:,]+`' | tail -1 | tr -d '`' | sed 's/^BENCH_REQUEST_LIMITS=//')
  if [ -z "$G_LIMITS" ]; then
    # an addendum that gives limits in seconds, or restates the hang's sentence, in any other form
    # would be passed over for the registration's own sentence: refused instead
    GADD=$(echo "$GSEC" | awk '/^### / {on = 1} on' | tr '\n' ' ' | sed 's/  */ /g')
    # (a here-string, not a pipe: grep -q's early exit would fail echo, and pipefail the test)
    if grep -qiE 'limit[^.]*[0-9]+ s(econds?)?\b|[0-9]+ s(econds?)?\b[^.]*limit|a hang: [0-9]' <<< "$GADD"; then
      echo "REFUSED: an addendum to Phase G gives request limits in seconds, but not as a backticked \`BENCH_REQUEST_LIMITS=1024:S,16384:S,65536:S,$G_TOP:S\` line, the one form bench/run_d.sh reads" >&2
      exit 2
    fi
    lim=$(echo "$GREG" | grep -oE 'a hang: [0-9]+ s at 1,024 and 16,384, [0-9]+ s at 65,536, [0-9]+ s at the top level' | head -1)
    read -r l1 l2 l3 < <(echo "$lim" | grep -oE '[0-9]+ s at' | grep -oE '^[0-9]+' | tr '\n' ' ')
    [ -n "${l3:-}" ] || { echo "REFUSED: PREREGISTRATION.md gives no request limits for Phase G" >&2; exit 2; }
    G_LIMITS="1024:$l1,16384:$l1,65536:$l2,$G_TOP:$l3"
  fi
  [[ $G_LIMITS =~ ^1024:[0-9]+,16384:[0-9]+,65536:[0-9]+,$G_TOP:[0-9]+$ ]] \
    || { echo "REFUSED: the registered request limits '$G_LIMITS' are not 1024, 16384, 65536 and $G_TOP" >&2; exit 2; }
  RUN_ENV=(BENCH_PROMPTS=longctx BENCH_CTX="$G_CTX" BENCH_KV=f16 BENCH_RESUME=on
           BENCH_REQUEST_LIMITS="$G_LIMITS" BENCH_PROMPT_MANIFEST_SHA="$GMAN_SHA")
fi
# Phase H (h1 and load-h1): Phase A's server and requests on the prompts of
# bench/prompts/h_prompts.jsonl, the arms on two builds (a name ending with
# -pr33778 on the #33778 build), request-level resume with one limit for every
# request, and both clock offsets at 0 for the whole invocation, as Phase G's
# (bench/H_HARNESS.md, items 7 to 9). Nothing of it is typed here: the limit, the
# prompt file's sha256 and the builds' record's are read from Phase H's section
# alone, from its `## Phase H:` heading to the next `## ` heading, its addenda (its
# `### ` parts) included, as GSEC cuts Phase G's; the #33778 build's binary from
# that record, by bench/h_builds.py, which refuses a record of another sha256.
# Phase I (i1 and load-i1) is the same on the #33778 build alone, its requests
# streamed but the -nostream arm's, at 2,048 tokens, every value read from Phase
# I's section alone by the same rules (bench/I_HARNESS.md, item 10).
# Phase M (m1 and load-m1) is Phase H's on the #33778 build alone, an arm ending
# with -mtp1207 loading the new model file, whose path and sha256 are read from
# Phase M's section alone by the same rules (bench/M_HARNESS.md, item 2).
# Phase I's revision of 2026-12-12 runs every arm on that file, its path, sha256
# and size read from Phase I's section alone as m1 reads Phase M's (NZ: a phase
# on the new file; bench/I_HARNESS.md, R3).
# Phase K (k1 and load-k1) is Phase M's server and requests on the new file alone, read from
# Phase K's section alone by the same rules, its second file's path, sha256 and size too, and
# its addenda held by a guard narrowed to request limits and the hang (bench/K_HARNESS.md, item 1).
# Phase N (n1 and load-n1) is Phase I's server and requests, streamed at 2,048 tokens, on one
# upstream build and two model files: Qwen4's new file and Qwen3.6's. Every value is read from
# Phase N's section alone by the same rules: the hang, the prompt file's sha256, each file's
# path, sha256 and size, and, from its dated addendum, the build's record's sha256 and the
# build's tree (bench/n_builds.py); the arms, the seed and the blocks from
# analysis/n_predictions.py through bench/n_plan.py (bench/N_HARNESS.md, item 2).
# Phase P (p1 and load-p1) is Phase N's server, build and requests on Qwen4's two files alone
# (PZ): the build's record and tree, the prompt file's sha256 and the files read as Phase N's,
# from Phase N's section and its addendum; the hang from Phase P's section; the arms, the seed,
# the blocks and the pilot's further prompts from analysis/p_predictions.py through
# bench/p_plan.py; no resume (bench/P_HARNESS.md, item 3).
# Phase Q (q1 and load-q1) is Phase N's server, build, requests and resume on Qwen4's two files alone
# (QQ, with PZ's reading of Phase N's section): the hang and the design from Phase Q's section; the arms,
# the seed, the blocks and the pilot's prompts from analysis/q_predictions.py through bench/q_plan.py; each
# arm's sampling and draft sampling the runner's, from bench/q_plan.py (bench/Q_HARNESS.md, item 4).
HZ=0
IZ=0
MZ=0
NZ=0
KZ=0
QZ=0
PZ=0
QQ=0
PH=
if [ "$RUN" = n1 ] || [ "$PILOT" = load-n1 ]; then PH=N; IZ=1; NZ=1; QZ=1; fi
if [ "$RUN" = p1 ] || [ "$PILOT" = load-p1 ]; then PH=P; IZ=1; NZ=1; QZ=1; PZ=1; fi
if [ "$RUN" = q1 ] || [ "$PILOT" = load-q1 ]; then PH=Q; IZ=1; NZ=1; QZ=1; QQ=1; fi
# Phase R (r1 and load-r1) is Phase P's server, build and requests on Qwen4's two files, the earlier one as
# MODEL_TARGET and the new one as the -mtp1207 arms' (RZ, with PZ's reading of Phase N's section): the hang
# from Phase R's section; the arms, the seed, the sub-blocks, the files and the pilot's further prompts from
# analysis/r_predictions.py through bench/r_plan.py; no resume (bench/R_HARNESS.md).
RZ=0
if [ "$RUN" = r1 ] || [ "$PILOT" = load-r1 ]; then PH=R; IZ=1; NZ=1; QZ=1; RZ=1; fi
# Phase S (s1 and load-s1) is Phase R's server, build and requests on the new file alone (SZ): the arms, the seed,
# the super-blocks, the file and the pilot's further prompts from analysis/s_predictions.py through
# bench/s_plan.py; the run reads Phase S's prompt file, the load pilot Phase H's (bench/S_HARNESS.md).
# Phase V (v1 and load-v1) is Phase S's harness (SZ) with its own plan, prompts, control and report, named by SP,
# SRUN, SPIL and SL; VZ adds BENCH_V_RUN (bench/V_HARNESS.md)
SZ=0 VZ=0 SP=s SRUN=s1 SPIL=load-s1 SL=S
if [ "$RUN" = v1 ] || [ "$PILOT" = load-v1 ]; then VZ=1 SP=v SRUN=v1 SPIL=load-v1 SL=V; fi
if [ "$RUN" = "$SRUN" ] || [ "$PILOT" = "$SPIL" ]; then PH=$SL; IZ=1; NZ=1; QZ=1; SZ=1; fi
# Qwen4's file alone, Phase N's section read for the prompt file and the files: Phases P and Q
ONE4=0
{ [ "$PZ" = 1 ] || [ "$QQ" = 1 ]; } && ONE4=1
# and Phase R: no file of Qwen3.6's, Phase N's section read for the prompt file, a crash classed from the kernel log
[ "$RZ" = 1 ] && ONE4=1
# and Phase S
[ "$SZ" = 1 ] && ONE4=1
if [ "$RUN" = h1 ] || [ "$PILOT" = load-h1 ]; then PH=H; fi
if [ "$RUN" = i1 ] || [ "$PILOT" = load-i1 ]; then PH=I; IZ=1; NZ=1; fi
if [ "$RUN" = m1 ] || [ "$PILOT" = load-m1 ]; then PH=M; MZ=1; NZ=1; fi
if [ "$RUN" = k1 ] || [ "$PILOT" = load-k1 ]; then PH=K; KZ=1; NZ=1; fi
if [ -n "$PH" ]; then
  ZERO=1
  HZ=1
  HSEC=$(awk -v h="## Phase $PH:" 'index($0, h) == 1 {on = 1; print; next} on && /^## / {exit} on' PREREGISTRATION.md)
  [ -n "$HSEC" ] || { echo "REFUSED: PREREGISTRATION.md has no \`## Phase $PH:\` section" >&2; exit 2; }
  HREG=$(echo "$HSEC" | tr '\n' ' ' | sed 's/  */ /g')
  # the hang's limit: the last backticked `BENCH_REQUEST_LIMITS=all:S` line, else the registered
  # sentence "A request unanswered within S s while its server lives is a hang"; any other
  # mention of the variable is refused, as for g1
  h_named=$(echo "$HREG" | grep -oE 'BENCH_REQUEST_LIMITS' | wc -l)
  h_lines=$(echo "$HREG" | grep -oE '`BENCH_REQUEST_LIMITS=all:[0-9]+`' | wc -l)
  [ "$h_named" = "$h_lines" ] \
    || { echo "REFUSED: Phase $PH's section names BENCH_REQUEST_LIMITS $h_named times, $h_lines of them as a backticked \`BENCH_REQUEST_LIMITS=all:S\`, the one form read" >&2; exit 2; }
  H_LIMIT=$(echo "$HREG" | grep -oE '`BENCH_REQUEST_LIMITS=all:[0-9]+`' | tail -1 | tr -d '`' | sed 's/^BENCH_REQUEST_LIMITS=all://')
  if [ -z "$H_LIMIT" ]; then
    # an addendum that gives a limit in seconds, or restates the hang's sentence, in any other
    # form would be passed over for the registration's own sentence: refused instead. Only
    # the addenda: the registered sentence itself reads as a limit in seconds.
    HADD=$(echo "$HSEC" | awk '/^### / {on = 1} on' | tr '\n' ' ' | sed 's/  */ /g')
    if [ "$PH" = K ]; then
      # Phase K's addenda name power limits and the seconds a limit's change is waited for, which
      # the guard above would refuse: Phase K's refuses a number of seconds ("s", "second" or
      # "seconds") only in a sentence that also holds one of the words of a request's limit
      KHANG=$(sed 's/\. /.\n/g' <<< "$HADD" | grep -E '[0-9] (s|seconds?)([^A-Za-z]|$)' \
        | grep -iE '(^|[^a-z])(request|hang|unanswered|time out|timed out|timeout|give up|wait)')
      if [ -n "$KHANG" ]; then
        echo "REFUSED: an addendum to Phase K gives a number of seconds in a sentence about a request's limit or the hang, but not as a backticked \`BENCH_REQUEST_LIMITS=all:S\` line, the one form bench/run_d.sh reads: $(head -1 <<< "$KHANG")" >&2
        exit 2
      fi
    elif grep -qiE 'limit[^.]*[0-9]+ s(econds?)?\b|[0-9]+ s(econds?)?\b[^.]*limit|a hang: [0-9]|unanswered within [0-9]' <<< "$HADD"; then
      echo "REFUSED: an addendum to Phase $PH gives a request limit in seconds, but not as a backticked \`BENCH_REQUEST_LIMITS=all:S\` line, the one form bench/run_d.sh reads" >&2
      exit 2
    fi
    h_said=$(echo "$HREG" | grep -oE 'A request unanswered within [0-9]+ s while its server lives is a hang')
    SAID_PH=$PH
    if { [ "$PH" = S ] || [ "$PH" = V ]; } && [ -z "$h_said" ]; then
      # Phase S's "Rules" are Phase R's, whose section gives the sentence; Phase V's are Phase S's
      SAID_PH=R
      h_said=$(awk 'index($0, "## Phase R:") == 1 {on = 1; print; next} on && /^## / {exit} on' PREREGISTRATION.md \
        | tr '\n' ' ' | sed 's/  */ /g' \
        | grep -oE 'A request unanswered within [0-9]+ s while its server lives is a hang')
    fi
    [ "$(echo "$h_said" | grep -c .)" = 1 ] \
      || { echo "REFUSED: Phase $SAID_PH's section gives the hang's sentence $(echo "$h_said" | grep -c .) times, not once" >&2; exit 2; }
    H_LIMIT=$(echo "$h_said" | grep -oE '[0-9]+')
  fi
  [[ $H_LIMIT =~ ^[1-9][0-9]*$ ]] \
    || { echo "REFUSED: the registered request limit '$H_LIMIT' is not a whole number of seconds" >&2; exit 2; }
  # "`bench/prompts/h_prompts.jsonl`, sha256 `<hex>`" (Phase H, "Prompts"; Phase I, "Prompts"), exactly once
  # Phases P and Q: Phase N's prompt file, its sha256 read from Phase N's section by the same rule
  SHA_PH=$PH SHA_REG=$HREG
  if [ "$ONE4" = 1 ]; then
    SHA_PH=N
    SHA_REG=$(awk 'index($0, "## Phase N:") == 1 {on = 1; print; next} on && /^## / {exit} on' PREREGISTRATION.md | tr '\n' ' ' | sed 's/  */ /g')
  fi
  HPROMPT_SHA=$(echo "$SHA_REG" | grep -oE '`bench/prompts/h_prompts\.jsonl`, sha256 `[0-9a-f]{64}`' | grep -oE '[0-9a-f]{64}')
  [ "$(echo "$HPROMPT_SHA" | grep -c .)" = 1 ] \
    || { echo "REFUSED: Phase $SHA_PH's section gives the prompt file's sha256 $(echo "$HPROMPT_SHA" | grep -c .) times, not once" >&2; exit 2; }
  if [ "$RUN" = "$SRUN" ]; then
    # Phase S's run reads its own prompt file, its sha256 from Phase S's section, exactly once; Phase V's too
    SPROMPT_SHA=$(echo "$HREG" | grep -oE "\`bench/prompts/${SP}_prompts\.jsonl\` \(sha256 \`[0-9a-f]{64}\`\)" | grep -oE '[0-9a-f]{64}')
    [ "$(echo "$SPROMPT_SHA" | grep -c .)" = 1 ] \
      || { echo "REFUSED: Phase $SL's section gives its prompt file's sha256 $(echo "$SPROMPT_SHA" | grep -c .) times, not once" >&2; exit 2; }
    HPROMPT_SHA=$SPROMPT_SHA
  fi
  # "`docs/builds/a274a3948-pr33778.PROVENANCE.txt` (sha256 <hex>)" (Phase H, "The two builds";
  # Phase I, "Build"), exactly once
  H_BIN_SUFFIX=-pr33778
  if [ "$QZ" = 1 ]; then
    # Phase N: its own build's record, `docs/builds/4897f0762-upstream.PROVENANCE.txt` (sha256 <hex>),
    # and the build's tree, each exactly once in the section, which only its dated addendum gives
    # (bench/n_builds.py `registered`); the plan, from analysis/n_predictions.py
    NPLAN=$(python3 bench/n_plan.py constants 2>&1) || { echo "REFUSED: bench/n_plan.py: $NPLAN" >&2; exit 2; }
    np() { sed -n "s/^$1=//p" <<< "$NPLAN"; }
    NFILES=$(python3 bench/n_plan.py files 2>&1) || { echo "REFUSED: bench/n_plan.py: $NFILES" >&2; exit 2; }
    N_RECORD=$(np BUILD_RECORD)
    N_REG=$(python3 bench/n_builds.py registered 2>&1) \
      || { echo "REFUSED: bench/n_builds.py: $N_REG; Phase N's dated addendum with the build's record's sha256 and tree is needed" >&2; exit 2; }
    read -r HREC_SHA N_TREE <<< "$N_REG"
    H_ALT=$(python3 bench/n_builds.py --record-sha "$HREC_SHA" get server 2>&1) \
      || { echo "REFUSED: bench/n_builds.py: $H_ALT" >&2; exit 2; }
    H_BIN_SUFFIX=$(np BIN_SUFFIX)
    if [ "$PZ" = 1 ]; then
      # Phase P: its plan, from analysis/p_predictions.py, its hang the section's, its build Phase N's
      PPLAN=$(python3 bench/p_plan.py constants 2>&1) || { echo "REFUSED: bench/p_plan.py: $PPLAN" >&2; exit 2; }
      pp() { sed -n "s/^$1=//p" <<< "$PPLAN"; }
      [ "$(pp HANG_S)" = "$H_LIMIT" ] \
        || { echo "REFUSED: Phase P's section gives the hang as $H_LIMIT s, analysis/p_predictions.py as $(pp HANG_S)" >&2; exit 2; }
      [ "$(pp BIN_SUFFIX)" = "$H_BIN_SUFFIX" ] && [ "$(pp BUILD_RECORD)" = "$N_RECORD" ] \
        || { echo "REFUSED: Phase P's build is not Phase N's: $(pp BIN_SUFFIX) $(pp BUILD_RECORD)" >&2; exit 2; }
      if [ "$RUN" = p1 ]; then
        [ "$SEED" = "$(pp SEED)" ] && [ "$ARMS" = "$(pp ARMS)" ] && [ "$REPEATS" = "$(pp BLOCKS)" ] \
          || { echo "REFUSED: p1's seed, arms and blocks here are not analysis/p_predictions.py's ($(pp SEED), $(pp ARMS), $(pp BLOCKS))" >&2; exit 2; }
      fi
      LOAD_P1=$(pp ARMS)
      P_PILOT_LONG=$(python3 bench/p_plan.py pilot 2>&1) || { echo "REFUSED: bench/p_plan.py: $P_PILOT_LONG" >&2; exit 2; }
    elif [ "$QQ" = 1 ]; then
      # Phase Q: its plan, from analysis/q_predictions.py, its hang and its design the section's, its build
      # Phase N's; the pilot runs the design's arms, each twice, on the first prompts
      QPLAN=$(python3 bench/q_plan.py constants 2>&1) || { echo "REFUSED: bench/q_plan.py: $QPLAN" >&2; exit 2; }
      qp() { sed -n "s/^$1=//p" <<< "$QPLAN"; }
      [ "$(qp HANG_S)" = "$H_LIMIT" ] \
        || { echo "REFUSED: Phase Q's section gives the hang as $H_LIMIT s, bench/q_plan.py as $(qp HANG_S)" >&2; exit 2; }
      [ "$(qp BIN_SUFFIX)" = "$H_BIN_SUFFIX" ] && [ "$(qp BUILD_RECORD)" = "$N_RECORD" ] \
        || { echo "REFUSED: Phase Q's build is not Phase N's: $(qp BIN_SUFFIX) $(qp BUILD_RECORD)" >&2; exit 2; }
      Q_DESIGN=$(python3 bench/q_plan.py design 2>&1) || { echo "REFUSED: bench/q_plan.py: $Q_DESIGN" >&2; exit 2; }
      case $Q_DESIGN in
        8x8) LOAD_Q1=$(qp ARMS); Q_BLOCKS=$(qp BLOCKS) ;;
        8x6) LOAD_Q1=$(qp ARMS); Q_BLOCKS=$(qp FALLBACK_BLOCKS) ;;
        6x6) LOAD_Q1=$(qp FALLBACK_ARMS); Q_BLOCKS=$(qp FALLBACK_BLOCKS) ;;
        *) echo "REFUSED: bench/q_plan.py names the design '$Q_DESIGN'" >&2; exit 2 ;;
      esac
      if [ "$RUN" = q1 ]; then
        [ "$SEED" = "$(qp SEED)" ] && [ "$ARMS" = "$(qp ARMS)" ] && [ "$REPEATS" = "$(qp BLOCKS)" ] \
          || { echo "REFUSED: q1's seed, arms and blocks here are not analysis/q_predictions.py's ($(qp SEED), $(qp ARMS), $(qp BLOCKS))" >&2; exit 2; }
        # the registered design: its arms and its blocks
        ARMS=$LOAD_Q1
        REPEATS=$Q_BLOCKS
      fi
      Q_PILOT_PROMPTS=$(python3 bench/q_plan.py pilot 2>&1) || { echo "REFUSED: bench/q_plan.py: $Q_PILOT_PROMPTS" >&2; exit 2; }
      Q_REPEATS=$(qp PILOT_REPEATS)
    elif [ "$RZ" = 1 ]; then
      # Phase R: its plan, from analysis/r_predictions.py, its hang the section's, its build Phase N's; the
      # pilot runs the twelve arms once, its MTP arms at two and four in flight on the further prompts too
      RPLAN=$(python3 bench/r_plan.py constants 2>&1) || { echo "REFUSED: bench/r_plan.py: $RPLAN" >&2; exit 2; }
      rp() { sed -n "s/^$1=//p" <<< "$RPLAN"; }
      [ "$(rp HANG_S)" = "$H_LIMIT" ] \
        || { echo "REFUSED: Phase R's section gives the hang as $H_LIMIT s, analysis/r_predictions.py as $(rp HANG_S)" >&2; exit 2; }
      [ "$(rp BIN_SUFFIX)" = "$H_BIN_SUFFIX" ] && [ "$(rp BUILD_RECORD)" = "$N_RECORD" ] \
        || { echo "REFUSED: Phase R's build is not Phase N's: $(rp BIN_SUFFIX) $(rp BUILD_RECORD)" >&2; exit 2; }
      if [ "$RUN" = r1 ]; then
        # the seed is not written here: tests/test_r_predictions.py lets no harness script name it
        SEED=$(rp SEED)
        [[ $SEED =~ ^[0-9]+$ ]] || { echo "REFUSED: bench/r_plan.py gives no seed for r1: '$SEED'" >&2; exit 2; }
        [ "$ARMS" = "$(rp ARMS)" ] && [ "$REPEATS" = "$(rp BLOCKS)" ] \
          || { echo "REFUSED: r1's arms and sub-blocks here are not analysis/r_predictions.py's ($(rp ARMS), $(rp BLOCKS))" >&2; exit 2; }
      fi
      LOAD_R1=$(rp ARMS)
      R_PILOT_LONG=$(python3 bench/r_plan.py pilot 2>&1) || { echo "REFUSED: bench/r_plan.py: $R_PILOT_LONG" >&2; exit 2; }
    elif [ "$SZ" = 1 ]; then
      # Phase S: its plan, from analysis/s_predictions.py, its hang Phase R's, its build Phase N's; the
      # pilot runs the sixteen arms once, its MTP arms at two and four in flight on the further prompts too
      SPLAN=$(python3 bench/${SP}_plan.py constants 2>&1) || { echo "REFUSED: bench/${SP}_plan.py: $SPLAN" >&2; exit 2; }
      sp() { sed -n "s/^$1=//p" <<< "$SPLAN"; }
      [ "$(sp HANG_S)" = "$H_LIMIT" ] \
        || { echo "REFUSED: Phase $SAID_PH's section gives the hang as $H_LIMIT s, analysis/${SP}_predictions.py as $(sp HANG_S)" >&2; exit 2; }
      [ "$(sp BIN_SUFFIX)" = "$H_BIN_SUFFIX" ] && [ "$(sp BUILD_RECORD)" = "$N_RECORD" ] \
        || { echo "REFUSED: Phase $SL's build is not Phase N's: $(sp BIN_SUFFIX) $(sp BUILD_RECORD)" >&2; exit 2; }
      if [ "$RUN" = "$SRUN" ]; then
        SEED=$(sp SEED)
        [[ $SEED =~ ^[0-9]+$ ]] || { echo "REFUSED: bench/${SP}_plan.py gives no seed for $SRUN: '$SEED'" >&2; exit 2; }
        [ "$ARMS" = "$(sp ARMS)" ] && [ "$REPEATS" = "$(sp BLOCKS)" ] \
          || { echo "REFUSED: $SRUN's arms and super-blocks here are not analysis/${SP}_predictions.py's ($(sp ARMS), $(sp BLOCKS))" >&2; exit 2; }
        [ "$(sp PROMPTS_SHA)" = "$HPROMPT_SHA" ] \
          || { echo "REFUSED: Phase $SL's section gives the prompt file's sha256 as $HPROMPT_SHA, analysis/${SP}_predictions.py as $(sp PROMPTS_SHA)" >&2; exit 2; }
      fi
      LOAD_S1=$(sp ARMS)
      S_PILOT_LONG=$(python3 bench/${SP}_plan.py pilot 2>&1) || { echo "REFUSED: bench/${SP}_plan.py: $S_PILOT_LONG" >&2; exit 2; }
    else
    [ "$(np HANG_S)" = "$H_LIMIT" ] \
      || { echo "REFUSED: Phase N's section gives the hang as $H_LIMIT s, analysis/n_predictions.py as $(np HANG_S)" >&2; exit 2; }
    fi
    if [ "$RUN" = n1 ]; then
      [ "$SEED" = "$(np SEED)" ] && [ "$ARMS" = "$(np ARMS)" ] && [ "$REPEATS" = "$(np BLOCKS)" ] \
        || { echo "REFUSED: n1's seed, arms and blocks here are not analysis/n_predictions.py's ($(np SEED), $(np ARMS), $(np BLOCKS))" >&2; exit 2; }
    fi
    LOAD_N1=$(np ARMS)
  else
  HREC_SHA=$(echo "$HREG" | grep -oE '`docs/builds/a274a3948-pr33778\.PROVENANCE\.txt` \(sha256 [0-9a-f]{64}\)' | grep -oE '[0-9a-f]{64}')
  [ "$(echo "$HREC_SHA" | grep -c .)" = 1 ] \
    || { echo "REFUSED: Phase $PH's section gives the builds' record's sha256 $(echo "$HREC_SHA" | grep -c .) times, not once" >&2; exit 2; }
  H_ALT=$(python3 bench/h_builds.py --record-sha "$HREC_SHA" get pr33778 server 2>&1) \
    || { echo "REFUSED: bench/h_builds.py: $H_ALT" >&2; exit 2; }
  fi
  RUN_ENV=(BENCH_PROMPTS=h100 BENCH_RESUME=on BENCH_REQUEST_LIMITS="all:$H_LIMIT"
           BENCH_PROMPT_FILE_SHA="$HPROMPT_SHA" BENCH_ALT_SERVER_BIN="$H_ALT" BENCH_BIN_SUFFIX="$H_BIN_SUFFIX"
           BENCH_BUILD_RECORD_SHA="$HREC_SHA")
  # Phase I: 2,048 tokens, the requests streamed but the -nostream arm's (bench/retest_runner.py)
  [ "$IZ" = 1 ] && RUN_ENV+=(BENCH_MAX_TOKENS=2048 BENCH_STREAM=on BENCH_NOSTREAM_SUFFIX=-nostream)
  if [ "$NZ" = 1 ] && [ "$ONE4" = 0 ]; then
    # "`models/UD-IQ4_XS-mtp1207/<file>`, sha256 `<hex>`, <N> bytes" (Phase M, "The two files";
    # Phase I's revision, "The file"), exactly once; Phase P's and Phase Q's are Phase N's, read below
    m_new=$(echo "$HREG" | grep -oE '`models/UD-IQ4_XS-mtp1207/[A-Za-z0-9_.-]+-00001-of-00002\.gguf`, sha256 `[0-9a-f]{64}`, [0-9,]+ bytes')
    [ "$(echo "$m_new" | grep -c .)" = 1 ] \
      || { echo "REFUSED: Phase $PH's section gives the new model file's path, sha256 and size $(echo "$m_new" | grep -c .) times, not once" >&2; exit 2; }
    M_NEW_REL=$(echo "$m_new" | cut -d'`' -f2)
    M_NEW_SHA=$(echo "$m_new" | grep -oE '[0-9a-f]{64}')
    M_NEW_BYTES=$(echo "$m_new" | grep -oE '[0-9,]+ bytes$' | tr -d ', bytes')
    M_NEW=$ROOT/$M_NEW_REL
    RUN_ENV+=(BENCH_ALT_MODEL="$M_NEW" BENCH_MODEL_SUFFIX=-mtp1207)
  fi
  if [ "$KZ" = 1 ]; then
    # Phase K: the new file's second file, in the new file's directory, exactly once; the runner
    # loads the new file alone, MODEL_TARGET included (the old first file is neither needed nor read)
    M_NEW2=${M_NEW/00001-of-00002/00002-of-00002}
    k_second=$(echo "$HREG" | grep -oE '`models/UD-IQ4_XS-mtp1207/[A-Za-z0-9_.-]+-00002-of-00002\.gguf`, sha256 `[0-9a-f]{64}`, [0-9,]+ bytes')
    [ "$(echo "$k_second" | grep -c .)" = 1 ] \
      || { echo "REFUSED: Phase K's section gives the second file's path, sha256 and size $(echo "$k_second" | grep -c .) times, not once" >&2; exit 2; }
    [ "$ROOT/$(echo "$k_second" | cut -d'`' -f2)" = "$M_NEW2" ] \
      || { echo "REFUSED: Phase K's section names the second file $(echo "$k_second" | cut -d'`' -f2), not the new file's own second split" >&2; exit 2; }
    K_SECOND_SHA=$(echo "$k_second" | grep -oE '[0-9a-f]{64}')
    K_SECOND_BYTES=$(echo "$k_second" | grep -oE '[0-9,]+ bytes$' | tr -d ', bytes')
    RUN_ENV+=(MODEL_TARGET="$M_NEW")
  fi
  if [ "$QZ" = 1 ]; then
    # Phase N: the three files are the ones bench/n_plan.py reads from the section, each form exactly
    # once, and holds to docs/weights/n_files.json: Qwen4's file, its second file, and Qwen3.6's; the
    # runner loads Qwen4's file as MODEL_TARGET and as the -mtp1207 arms' file, on the one build's binary
    read -r M_NEW_REL M_NEW_SHA M_NEW_BYTES <<< "$(awk '$1 == "qwen4" {print $2, $3, $4}' <<< "$NFILES")"
    read -r K_SECOND_REL K_SECOND_SHA K_SECOND_BYTES <<< "$(awk '$1 == "qwen4-second" {print $2, $3, $4}' <<< "$NFILES")"
    read -r N_Q36_REL N_Q36_SHA N_Q36_BYTES <<< "$(awk '$1 == "qwen36" {print $2, $3, $4}' <<< "$NFILES")"
    M_NEW=$ROOT/$M_NEW_REL
    M_NEW2=$ROOT/$K_SECOND_REL
    N_Q36=$ROOT/$N_Q36_REL
    if [ "$PZ" = 1 ]; then
      # Phase P: Qwen4's file alone, no second model, and no resume: a crashed arm-run is run again whole
      RUN_ENV=("${RUN_ENV[@]/#BENCH_RESUME=on/BENCH_RESUME=off}")
      RUN_ENV+=(MODEL_TARGET="$M_NEW" LLAMA_SERVER_BIN="$H_ALT" BENCH_N_BUILD=on BENCH_P_RUN=on
                BENCH_ALT_MODEL="$M_NEW" BENCH_MODEL_SUFFIX="$(pp MODEL_SUFFIX)")
    elif [ "$QQ" = 1 ]; then
      # Phase Q: Qwen4's file alone, no second model, Phase N's resume; the run names its design, and the
      # runner reads each arm's sampling from bench/q_plan.py (BENCH_Q_ROUND is set per retry round below)
      RUN_ENV+=(MODEL_TARGET="$M_NEW" LLAMA_SERVER_BIN="$H_ALT" BENCH_N_BUILD=on BENCH_Q_RUN=on
                BENCH_ALT_MODEL="$M_NEW" BENCH_MODEL_SUFFIX="$(qp MODEL_SUFFIX)")
      [ "$RUN" = q1 ] && RUN_ENV+=(BENCH_Q_DESIGN="$Q_DESIGN")
    elif [ "$RZ" = 1 ]; then
      # Phase R: the earlier file, which the arms without -mtp1207 load as MODEL_TARGET, and the new one, the
      # -mtp1207 arms' BENCH_ALT_MODEL, each with its second split, from bench/r_plan.py's `files`: the form
      # Phase R's section gives, held to "Host and build", to docs/weights/n_files.json and to Phase N's record
      RFILES=$(python3 bench/r_plan.py files 2>&1) || { echo "REFUSED: bench/r_plan.py: $RFILES" >&2; exit 2; }
      rf() { awk -v m="$1" '$1 == m {print $2, $3, $4}' <<< "$RFILES"; }
      read -r R_OLD_REL R_OLD_SHA R_OLD_BYTES <<< "$(rf qwen4-old)"
      read -r R_OLD2_REL R_OLD2_SHA R_OLD2_BYTES <<< "$(rf qwen4-old-second)"
      read -r M_NEW_REL M_NEW_SHA M_NEW_BYTES <<< "$(rf qwen4)"
      read -r K_SECOND_REL K_SECOND_SHA K_SECOND_BYTES <<< "$(rf qwen4-second)"
      M_OLD=$ROOT/$R_OLD_REL
      M_OLD2=$ROOT/$R_OLD2_REL
      M_NEW=$ROOT/$M_NEW_REL
      M_NEW2=$ROOT/$K_SECOND_REL
      # a crashed arm-run is run again whole, so no resume (the later assignment wins over the one above)
      RUN_ENV+=(MODEL_TARGET="$M_OLD" LLAMA_SERVER_BIN="$H_ALT" BENCH_N_BUILD=on)
      RUN_ENV+=(BENCH_RESUME=off BENCH_P_RUN=on BENCH_R_RUN=on BENCH_ALT_MODEL="$M_NEW"
                BENCH_MODEL_SUFFIX="$(rp MODEL_SUFFIX)")
    elif [ "$SZ" = 1 ]; then
      # Phase S: the new file alone, as MODEL_TARGET and as the -mtp1207 arms' file, which every arm is; its two
      # splits from bench/s_plan.py's `files`: Phase R's rows of it, held as Phase R holds them
      SFILES=$(python3 bench/${SP}_plan.py files 2>&1) || { echo "REFUSED: bench/${SP}_plan.py: $SFILES" >&2; exit 2; }
      sf() { awk -v m="$1" '$1 == m {print $2, $3, $4}' <<< "$SFILES"; }
      read -r M_NEW_REL M_NEW_SHA M_NEW_BYTES <<< "$(sf qwen4)"
      read -r K_SECOND_REL K_SECOND_SHA K_SECOND_BYTES <<< "$(sf qwen4-second)"
      M_NEW=$ROOT/$M_NEW_REL
      M_NEW2=$ROOT/$K_SECOND_REL
      # no resume, as Phase P's: a crashed arm-run is run again whole (the later assignment wins)
      RUN_ENV+=(MODEL_TARGET="$M_NEW" LLAMA_SERVER_BIN="$H_ALT" BENCH_N_BUILD=on BENCH_RESUME=off BENCH_P_RUN=on)
      RUN_ENV+=(BENCH_S_RUN=on BENCH_ALT_MODEL="$M_NEW" BENCH_MODEL_SUFFIX="$(sp MODEL_SUFFIX)")
      [ "$VZ" = 1 ] && RUN_ENV+=(BENCH_V_RUN=on)
    else
    RUN_ENV+=(MODEL_TARGET="$M_NEW" LLAMA_SERVER_BIN="$H_ALT" BENCH_N_BUILD=on BENCH_ALT_MODEL2="$N_Q36"
              BENCH_MODEL2_SUFFIX="$(np MODEL2_SUFFIX)" BENCH_MODEL2_DROP="$(np MODEL2_DROP)"
              BENCH_MODEL_ARCH="$(np MODEL_ARCH)" BENCH_MODEL2_ARCH="$(np MODEL2_ARCH)" BENCH_D2T_LOG="$(np D2T_LOG)")
    fi
  fi
fi
# Phase J (j1 and load-j1): Phase G's long prompts at 65,536 and the top level, streamed
# but the -nostream arm's, on the #33778 build and two model files, with both clock offsets
# at 0 (bench/J_HARNESS.md, item 6). Every value is read from Phase J's section alone, from
# its `## Phase J:` heading to the next `## ` heading, its addenda (its `### ` parts)
# included, each exactly once: the two manifests' sha256, the builds' record's, the hang's
# limits and each model file's path, sha256 and size; and the addenda's `J_CTX`,
# `J_MANIFEST_SHA256`, `J_REQUEST_LIMITS` and `J_FALLBACK` lines, each alone on its line.
# analysis/j_report.py's `registered()` reads them by the same rules, and a test holds the two
# together.
JZ=0
if [ "$RUN" = j1 ] || [ "$PILOT" = load-j1 ]; then
  JZ=1
  HZ=1
  NZ=1
  ZERO=1
  JSEC=$(awk '/^## Phase J:/ {on = 1; print; next} on && /^## / {exit} on' PREREGISTRATION.md)
  [ -n "$JSEC" ] || { echo "REFUSED: PREREGISTRATION.md has no \`## Phase J:\` section" >&2; exit 2; }
  JREG=$(echo "$JSEC" | tr '\n' ' ' | sed 's/  */ /g')
  # j_once VAR WHAT PATTERN: the pattern's one match in the section, or a refusal
  j_once() {
    local got n
    got=$(echo "$JREG" | grep -oE "$3")
    n=$(echo "$got" | grep -c .)
    [ "$n" = 1 ] || { echo "REFUSED: Phase J's section gives $2 $n times, not once" >&2; exit 2; }
    printf -v "$1" '%s' "$got"
  }
  j_once JM114 "the prompts' manifest at -c 114688" '`bench/g_prompts_manifest_114688\.json`, sha256 `[0-9a-f]{64}`'
  j_once JM106 "the prompts' manifest at -c 106496" '`bench/g_prompts_manifest_106496\.json`, sha256 `[0-9a-f]{64}`'
  j_once JREC "the builds' record's sha256" '`docs/builds/a274a3948-pr33778\.PROVENANCE\.txt` \(sha256 [0-9a-f]{64}\)'
  j_once JHANG "the hang's limits" 'is a hang: [0-9]+ s at 65,536 and [0-9]+ s at 113,664\.'
  M_REL=${M#"$ROOT"/}
  M2_REL=${M2#"$ROOT"/}
  j_once JOLD "the old model file's path, sha256 and size" "\`${M_REL//./\\.}\`, sha256 \`[0-9a-f]{64}\`, [0-9,]+ bytes"
  j_once JSECOND "the second file's path, sha256 and size" "\`${M2_REL//./\\.}\`, sha256 \`[0-9a-f]{64}\`, [0-9,]+ bytes"
  j_once JNEW "the new model file's path, sha256 and size" \
    '`models/UD-IQ4_XS-mtp1207/[A-Za-z0-9_.-]+-00001-of-00002\.gguf`, sha256 `[0-9a-f]{64}`, [0-9,]+ bytes'
  JM114=$(echo "$JM114" | grep -oE '[0-9a-f]{64}')
  JM106=$(echo "$JM106" | grep -oE '[0-9a-f]{64}')
  HREC_SHA=$(echo "$JREC" | grep -oE '[0-9a-f]{64}')
  read -r JH1 JH2 < <(echo "$JHANG" | grep -oE '[0-9]+ s at' | grep -oE '^[0-9]+' | tr '\n' ' ')
  J_OLD_SHA=$(echo "$JOLD" | grep -oE '[0-9a-f]{64}')
  J_OLD_BYTES=$(echo "$JOLD" | grep -oE '[0-9,]+ bytes$' | tr -d ', bytes')
  J_SECOND_SHA=$(echo "$JSECOND" | grep -oE '[0-9a-f]{64}')
  J_SECOND_BYTES=$(echo "$JSECOND" | grep -oE '[0-9,]+ bytes$' | tr -d ', bytes')
  M_NEW_REL=$(echo "$JNEW" | cut -d'`' -f2)
  M_NEW_SHA=$(echo "$JNEW" | grep -oE '[0-9a-f]{64}')
  M_NEW_BYTES=$(echo "$JNEW" | grep -oE '[0-9,]+ bytes$' | tr -d ', bytes')
  M_NEW=$ROOT/$M_NEW_REL
  # the old file and the second file are Phase M's, "Host and build"'s: the hash below passes
  # bench/m_models.py those, which are therefore Phase J's section's
  for x in "$M_REL $J_OLD_SHA $J_OLD_BYTES" "$M2_REL $J_SECOND_SHA $J_SECOND_BYTES"; do
    read -r rel sha bytes <<< "$x"
    hreg=$(grep -E "^\s*- \`${rel##*UD-IQ4_XS}\` [0-9,]+ bytes, \`[0-9a-f]{64}\`" PREREGISTRATION.md | head -1)
    [ "$(echo "$hreg" | grep -oE '[0-9a-f]{64}')" = "$sha" ] && [ "$(echo "$hreg" | grep -oE '[0-9,]+ bytes' | tr -d ', bytes')" = "$bytes" ] \
      || { echo "REFUSED: Phase J's section gives $rel sha256 $sha and $bytes bytes, not the registered file's (\"Host and build\")" >&2; exit 2; }
  done
  # the addenda: each form alone on its line, every mention of the four names one of them
  JADD=$(echo "$JSEC" | awk '/^### / {on = 1} on')
  J_FORMS='^[[:space:]]*`J_(CTX|MANIFEST_SHA256|REQUEST_LIMITS|FALLBACK)=[^`]*`[[:space:]]*$'
  for v in J_CTX J_MANIFEST_SHA256 J_REQUEST_LIMITS J_FALLBACK; do
    named=$(grep -oE "\b$v\b" <<< "$JADD" | wc -l)
    lines=$(grep -cE "^[[:space:]]*\`$v=[^\`]*\`[[:space:]]*\$" <<< "$JADD")
    [ "$named" = "$lines" ] \
      || { echo "REFUSED: an addendum to Phase J names $v $named times, $lines of them alone on a line as a backticked \`$v=...\`, the one form read" >&2; exit 2; }
    [ "$lines" -le 1 ] || { echo "REFUSED: the addenda to Phase J give $v $lines times, not once" >&2; exit 2; }
  done
  JC=$(grep -E '^[[:space:]]*`J_CTX=' <<< "$JADD" | grep -oE '=[^`]*' | tr -d '=')
  JMS=$(grep -E '^[[:space:]]*`J_MANIFEST_SHA256=' <<< "$JADD" | grep -oE '=[^`]*' | tr -d '=')
  JL=$(grep -E '^[[:space:]]*`J_REQUEST_LIMITS=' <<< "$JADD" | grep -oE '=[^`]*' | sed 's/^=//')
  JF=$(grep -E '^[[:space:]]*`J_FALLBACK=' <<< "$JADD" | grep -oE '=[^`]*' | tr -d '=')
  # the guard: with the form lines left out, no sentence gives a limit in seconds, the hang's
  # words with a number, or a context as a backticked `-c N`
  JREST=$(grep -vE "$J_FORMS" <<< "$JADD" | tr '\n' ' ' | sed 's/  */ /g')
  if grep -qiE 'limit[^.]*[0-9]+ s(econds?)?\b|[0-9]+ s(econds?)?\b[^.]*limit|a hang: [0-9]|unanswered within [0-9]|`-c [0-9]+`' <<< "$JREST"; then
    echo "REFUSED: an addendum to Phase J gives a limit in seconds or a context other than in the backticked forms \`J_CTX=C\`, \`J_MANIFEST_SHA256=H\`, \`J_REQUEST_LIMITS=65536:A,T:B\` and \`J_FALLBACK=106496\`, alone on their lines" >&2
    exit 2
  fi
  # the forms against each other and against the section
  [ -z "$JF" ] || [ "$JF" = 106496 ] || { echo "REFUSED: \`J_FALLBACK=$JF\`: the fallback is 106496" >&2; exit 2; }
  if [[ -n $JC && -z $JMS || -z $JC && -n $JMS ]]; then
    echo "REFUSED: an addendum to Phase J gives \`J_CTX\` and \`J_MANIFEST_SHA256\` together, or neither" >&2; exit 2
  fi
  if [ -n "$JC" ]; then
    case $JC in 114688) want=$JM114 ;; 106496) want=$JM106 ;;
      *) echo "REFUSED: \`J_CTX=$JC\` is not 114688 or 106496" >&2; exit 2 ;; esac
    [ "$JMS" = "$want" ] || { echo "REFUSED: \`J_MANIFEST_SHA256=$JMS\` is not the sha256 Phase J's section gives the manifest at -c $JC" >&2; exit 2; }
    if [ "$JC" = 106496 ] && [ -z "$JF" ]; then
      echo "REFUSED: \`J_CTX=106496\` without \`J_FALLBACK=106496\`: the run is held to 106,496 only after a pilot at 114,688 failed the margin" >&2; exit 2
    fi
    if [ "$JC" = 114688 ] && [ -n "$JF" ]; then
      echo "REFUSED: \`J_CTX=114688\` with \`J_FALLBACK=106496\`: the forms disagree" >&2; exit 2
    fi
  fi
  [ -z "$JL" ] || [ -n "$JC" ] || { echo "REFUSED: \`J_REQUEST_LIMITS\` without \`J_CTX\`: its top level is the context's" >&2; exit 2; }
  if [ "$RUN" = j1 ]; then
    [ -n "$JC" ] || { echo "REFUSED: D_RUN=j1 needs the pilot's addendum: \`J_CTX=C\` and \`J_MANIFEST_SHA256=H\`, each alone on its line" >&2; exit 2; }
    J_CTX=$JC
  elif [ -n "$JF" ]; then
    J_CTX=106496
  else
    J_CTX=114688
  fi
  J_TOP=$((J_CTX - 1024))
  if [ "$J_CTX" = 114688 ]; then JMAN_SHA=$JM114; else JMAN_SHA=$JM106; fi
  if [ -n "$JL" ]; then
    [[ $JL =~ ^65536:[1-9][0-9]*,$J_TOP:[1-9][0-9]*$ ]] \
      || { echo "REFUSED: \`J_REQUEST_LIMITS=$JL\` is not 65536:A,$J_TOP:B in whole seconds of at least 1" >&2; exit 2; }
    J_LIMITS=$JL
  else
    [[ ${JH1:-} =~ ^[1-9][0-9]*$ && ${JH2:-} =~ ^[1-9][0-9]*$ ]] \
      || { echo "REFUSED: Phase J's hang limits are not whole seconds ('${JH1:-}', '${JH2:-}')" >&2; exit 2; }
    J_LIMITS="65536:$JH1,$J_TOP:$JH2"
  fi
  H_ALT=$(python3 bench/h_builds.py --record-sha "$HREC_SHA" get pr33778 server 2>&1) \
    || { echo "REFUSED: bench/h_builds.py: $H_ALT" >&2; exit 2; }
  RUN_ENV=(BENCH_PROMPTS=longctx BENCH_CTX="$J_CTX" BENCH_KV=f16 BENCH_RESUME=on BENCH_REQUEST_LIMITS="$J_LIMITS"
           BENCH_PROMPT_MANIFEST_SHA="$JMAN_SHA" BENCH_ALT_SERVER_BIN="$H_ALT" BENCH_BIN_SUFFIX=-pr33778
           BENCH_BUILD_RECORD_SHA="$HREC_SHA" BENCH_STREAM=on BENCH_NOSTREAM_SUFFIX=-nostream
           BENCH_ALT_MODEL="$M_NEW" BENCH_MODEL_SUFFIX=-mtp1207)
fi
# Phase K's plan: the arms, the seed, the limits, the blocks and the waits, from
# analysis/k2_predictions.py through bench/k_plan.py, which checks the blocks against
# analysis/k2_predictions_output.md's table and analysis/d_report.py's RUNS["k1"]; k1's typed
# seed and arms above must be the same. Every check of the card in Phase K reads the enforced
# limit too (bench/gpu_state.sh --limit), at 420 W until a block's limit is set.
if [ "$KZ" = 1 ]; then
  ZERO=1
  KPLAN=$(python3 bench/k_plan.py constants 2>&1) || { echo "REFUSED: bench/k_plan.py: $KPLAN" >&2; exit 2; }
  KBLOCKS=$(python3 bench/k_plan.py blocks 2>&1) || { echo "REFUSED: bench/k_plan.py: $KBLOCKS" >&2; exit 2; }
  kp() { sed -n "s/^$1=//p" <<< "$KPLAN"; }
  K_ARMS=$(kp ARMS) K_BASE=$(kp BASE) K_REF=$(kp REF) K_FLOOR_S=$(kp FLOOR_S) K_P8_WAIT_S=$(kp P8_WAIT_S)
  K_STALL_S=$(kp STALL_S) K_SETTLE=$(kp SETTLE)
  read -r -a K_LIMITS <<< "$(kp LIMITS | tr ',' ' ')"
  if [ "$RUN" = k1 ]; then
    [ "$SEED" = "$(kp SEED)" ] && [ "$ARMS" = "$K_ARMS" ] && [ "$REPEATS" = "$(kp BLOCKS)" ] \
      || { echo "REFUSED: k1's seed, arms and blocks here are not analysis/k2_predictions.py's ($(kp SEED), $K_ARMS, $(kp BLOCKS))" >&2; exit 2; }
  fi
  [ "$K_REF" = 420 ] && [ "${K_LIMITS[0]}" = "$K_REF" ] \
    || { echo "REFUSED: Phase K's plan does not start at 420 W: $(kp LIMITS)" >&2; exit 2; }
  LOAD_K1=$K_ARMS
fi
# the load pilot: the drafter, MTP depths 7 and 8, the n-gram types, four and
# eight in flight with thinking on; depth 4 free and capped with thinking off
LOAD_ON=spec-ext-n4,spec-mtpe-n7,spec-mtpe-n8,ngram-cache,ngram-mod-n24,ngram-map-k4v-m8,baseline-c4,spec-mtpe-n2-c4,baseline-c8,spec-mtpe-n2-c8,spec-mtpe-n1-c8
LOAD_OFF=spec-mtpe-n4,spec-mtpe-n4-cap
# Phase E's load pilot: its eight MTP arms, the positive control's records
LOAD_E1=spec-mtpe-n1,spec-mtpe-n2,spec-mtpe-n2-p30,spec-mtpe-n4-p30,spec-mtpe-n8-p30,spec-mtpe-n2-p75,spec-mtpe-n4-p75,spec-mtpe-n8-p75
# Phase F's load pilot: its ten arms, the positive control's records
LOAD_F1=baseline,spec-mtpe-n1,spec-mtpe-n2,spec-mtpe-n2-p30,baseline-g0,spec-mtpe-n1-g0,spec-mtpe-n2-g0,spec-mtpe-n2-p30-g0,spec-mtpe-n2-r0,spec-mtpe-n2-p30-r0
case $PILOT in
  0) OUT=$ROOT/results/${RUN}_$STAMP ;;
  load|load-e1|load-f1|load-g1|load-h1|load-i1|load-m1|load-j1|load-k1|load-n1|load-p1|load-q1|load-r1|load-s1|load-v1) [ -z "$RUN" ] || { echo "REFUSED: D_PILOT=$PILOT is a pilot of its own; unset D_RUN" >&2; exit 2; }
        case $PILOT in load) OUT=$ROOT/results/pilot/dload_$STAMP ;; load-e1) OUT=$ROOT/results/pilot/eload_$STAMP ;;
                       load-f1) OUT=$ROOT/results/pilot/fload_$STAMP ;; load-g1) OUT=$ROOT/results/pilot/gload_$STAMP ;;
                       load-h1) OUT=$ROOT/results/pilot/hload_$STAMP ;; load-i1) OUT=$ROOT/results/pilot/iload_$STAMP ;;
                       load-m1) OUT=$ROOT/results/pilot/mload_$STAMP ;; load-j1) OUT=$ROOT/results/pilot/jload_$STAMP ;;
                       load-k1) OUT=$ROOT/results/pilot/kload_$STAMP ;; load-n1) OUT=$ROOT/results/pilot/nload_$STAMP ;;
                       load-p1) OUT=$ROOT/results/pilot/pload_$STAMP ;; load-q1) OUT=$ROOT/results/pilot/qload_$STAMP ;;
                       load-s1) OUT=$ROOT/results/pilot/sload_$STAMP ;;
                       load-v1) OUT=$ROOT/results/pilot/vload_$STAMP ;;
                       load-r1) OUT=$ROOT/results/pilot/rload_$STAMP ;; esac ;;
esac
# a directory that exists holds another run's files; nothing is written into it
[ -e "$OUT" ] && { echo "REFUSED: $OUT exists" >&2; exit 2; }
# Every lock a run in this repository or qwen3.6's takes, wherever this
# checkout is: a worktree's own lock alone would not keep out a run elsewhere.
LOCKS=()
for L in "$ROOT/.gpu-in-use.lock" "$HOME/.gpu-in-use.lock" \
         "$HOME/dev/qwen4-speculative-decoding-rtx3090/.gpu-in-use.lock" \
         "$HOME/dev/qwen3.6-speculative-decoding-rtx3090/.gpu-in-use.lock"; do
  dup=0
  for K in "${LOCKS[@]}"; do [ "$(realpath -m "$K")" = "$(realpath -m "$L")" ] && dup=1; done
  [ "$dup" = 0 ] && [ -d "$(dirname "$L")" ] && LOCKS+=("$L")
done
CLIENT_CPUS=8-10
TELE_CPU=11
# Every arm's server gets these, so the arms' argv differ only in speculation
# and slots (Phase A's argv). One slot comes from BENCH_PIN_SLOTS.
EXTRA="-cram 0 --no-cache-prompt -ctkd f16 -ctvd f16 --spec-draft-p-min 0 --spec-draft-sampling greedy"
# llama-server reads LLAMA_ARG_* and LLAMA_TRACE, ggml reads GGML_*, CUDA and
# cuBLAS read CUDA_*, CUBLAS_* and NVIDIA_TF32_OVERRIDE, the dynamic loader
# LD_PRELOAD and LD_LIBRARY_PATH, Python PYTHONPATH and PYTHONHOME, and the
# runner BENCH_* and MODEL_*: none may reach a run from the operator's shell.
# The runner sets CUDA_VISIBLE_DEVICES itself.
for v in $(compgen -e | grep -E '^(LLAMA_|GGML_|CUDA_|CUBLAS_|BENCH_|MODEL_|OMP_|GOMP_|KMP_)'); do unset "$v"; done
unset LD_PRELOAD LD_LIBRARY_PATH PYTHONPATH PYTHONHOME NVIDIA_TF32_OVERRIDE
export LLAMA_SERVER_BIN=$SERVER MODEL_TARGET=$M BENCH_GPU=0 BENCH_PORT=18131 \
       BENCH_MAX_TOKENS=512 BENCH_FLAVOR=master BENCH_PROMPTS=mtbench40 BENCH_CTX=16384 \
       BENCH_ENGRAM=copy BENCH_PIN_CPUS=0-7 BENCH_THREADS=8 BENCH_THINK=on \
       BENCH_CONCURRENCY=1 BENCH_LOGPROBS=off BENCH_CACHE_PROMPT=off \
       BENCH_LOG_VERBOSITY=4 BENCH_SERVER_EXTRA="$EXTRA" BENCH_PIN_SLOTS=on \
       BENCH_CRASH_GATE="bash bench/gpu_state.sh --expect" PYTHONDONTWRITEBYTECODE=1
[ ${#RUN_ENV[@]} -gt 0 ] && export "${RUN_ENV[@]}"
# g1 and load-g1: the crash gate and the driver's pid reach the runner only once
# the offsets are zeroed, on run_square's env -i line (ZERO_ENV, below)
[ "$ZERO" = 1 ] && unset BENCH_CRASH_GATE
ZERO_ENV=()
# The runner, and every server it starts, get this environment and nothing
# else: a list of what may pass rather than of what may not, so a variable
# nobody thought of (GLIBC_TUNABLES, MALLOC_*, LD_AUDIT) cannot reach a run.
RUNNER_ENV=(PATH="$PATH" HOME="$HOME")
for v in LANG LC_ALL TZ USER; do [ -n "${!v+x}" ] && RUNNER_ENV+=("$v=${!v}"); done
while IFS= read -r kv; do RUNNER_ENV+=("$kv"); done \
  < <(env | grep -E '^(BENCH_[A-Z0-9_]+|MODEL_[A-Z_]+|LLAMA_SERVER_BIN|PYTHONDONTWRITEBYTECODE)=')
# D_ENV_ONLY=1: print the runner's environment, NUL-separated, and stop here, before anything touches the
# host. Phase T's driver on the second host (bench/t_run.py) takes this phase's environment from it.
if [ "${D_ENV_ONLY:-0}" = 1 ]; then printf '%s\0' "${RUNNER_ENV[@]}"; exit 0; fi
# how long one observation may take: a clock check, the kernel log, ps
OBS_TIMEOUT=60

# A refusal before the run is armed leaves nothing behind; a stop after it
# writes its reason to the run's directory as well.
die() {
  trap '' PIPE
  echo "REFUSED: $*" >&2
  [ "${ARMED:-0}" = 1 ] && printf '%s\n' "$*" >> "$OUT/STOPPED.txt"
  exit 2
}

# ---- lock first, then check; the run's directory is made once every check passed
TAKEN=()
for L in "${LOCKS[@]}"; do
  if ( set -C; printf 'pid=%s phase D qwen4 since %s out=%s\n' "$$" "$(date -Iseconds)" "$OUT" > "$L" ) 2>/dev/null; then
    TAKEN+=("$L")
  else
    for T in "${TAKEN[@]}"; do rm -f "$T"; done
    echo "REFUSED: lock $L is held: $(cat "$L" 2>/dev/null)" >&2; exit 2
  fi
done

# the preflight's records, moved into the run's directory once it exists
PRE=$(mktemp -d)
PIDS=$PRE/.pids
declare -A WAITPID=()
# spawn NAME CMD...: CMD runs as the leader of a new session; before it execs, it records its own identity
# (pid and pidfd inode, bench/own_signal.py) in $PIDS/NAME, so every later signal names that process and no
# other, never by its session, its name or its environment. stop NAME signals that process and its descendants
# in its session (`own_signal.py --stop`), each pinned by a pidfd; a process that left the session (the
# runner's servers, each in a session of its own) is stopped from its own record.
OWN=bench/own_signal.py
spawn() {
  local name=$1; shift
  rm -f "$PIDS/$name"
  setsid -w bash -c 'python3 "$1" --record "$0" "$2" $$ || exit 125; shift 2; exec "$@"' \
    "$PIDS/$name" "$OWN" "$name" "$@" < /dev/null &
  WAITPID[$name]=$!
  local i
  for i in $(seq 1 50); do [ -s "$PIDS/$name" ] && return 0; sleep 0.1; done
  # our own job, still in this shell's table, so its pid is still its own
  jobs -rp | grep -qx "${WAITPID[$name]}" && kill -KILL "${WAITPID[$name]}" 2>/dev/null
  return 1
}
# alive NAME: the recorded process runs (its pid and inode both)
alive() { local p i w; [ -s "$PIDS/$1" ] && read -r p i w < "$PIDS/$1" && python3 "$OWN" --alive "$p" "$i" 2>/dev/null; }
# pid_of NAME: the recorded pid, for a message
pid_of() { local p i w; read -r p i w < "$PIDS/$1" 2>/dev/null; echo "$p"; }
# this run's llama-servers, as the runner recorded them when it started each (bench/retest_runner.py
# `own_spawn`): the pids of those still running, for a refusal
run_servers() { python3 "$OWN" --living "$PIDS/servers" 2>/dev/null | awk '{print $2}'; return 0; }
# stop NAME: TERM the tree and continue it (a tree the cleanup stopped), KILL what is left after 120 s,
# reap. The runner's TERM handler stops its server, which may take 30 s for a TERM, 15 more for a KILL and
# 60 for the card's memory to settle; its servers, which the cleanup may have stopped, are continued first,
# so that its TERM to its server is acted on, not left pending until its KILL 30 s later.
stop() {
  local name=$1
  [ "$name" = runner ] && [ -e "$PIDS/servers" ] && python3 "$OWN" --file CONT "$PIDS/servers" > /dev/null 2>&1
  [ -s "$PIDS/$name" ] && python3 "$OWN" --stop 120 "$PIDS/$name" > /dev/null 2>&1
  [ -n "${WAITPID[$name]:-}" ] && wait "${WAITPID[$name]}" 2>/dev/null
  unset "WAITPID[$name]"
  # kept, apart, for the leak check at the end
  mkdir -p "$PIDS/.stopped" && [ -e "$PIDS/$name" ] && mv -f "$PIDS/$name" "$PIDS/.stopped/$name.$(date +%s%N)"
  rm -f "$PIDS/$name"
}
# g1 and load-g1: both clock offsets at 0, as bench/run_replay.sh --zero-offsets
# sets them (reviewed in PR #29; docs/xid_replay.md, "Zeroed clock offsets").
# Copied, not sourced: tests.test_prefill_replay's kits copy run_replay.sh and a
# fixed list of files, so a file both drivers sourced would be missing there.
# The offsets as the boot service applies them, read and set through the
# headless Xorg on :0 under sudo -n. OFFSETS_SET is set before the call that
# zeroes them and cleared once they are restored; OFFSETS_FAILED says why the
# restore, or the card's state after it, failed.
BOOT_CORE=100
BOOT_MEM=800
NVS_CORE='[gpu:0]/GPUGraphicsClockOffsetAllPerformanceLevels'
NVS_MEM='[gpu:0]/GPUMemoryTransferRateOffsetAllPerformanceLevels'
OFFSETS_SET=0
OFFSETS_FAILED=
# Phase K: why the limit's restore, or the card's state after it, failed (k_restore)
POWER_FAILED=
# Phase K: the restore's set was refused while a server of the run was neither stopped nor stuck (k_restore)
K_RESTORE_REFUSED=0
ZEROED=
# what every check of the card expects: the offsets as booted, or, once they
# are zeroed, 0 and 0 with the maximum clocks recorded then
STATE_EXPECT=(--expect)
STATE_DESC="the one every phase ran in"
# a load pilot's lines carry no clock time: it would give the pilot's duration
offsets_record() {
  local line="$*"
  [ "$PILOT" = 0 ] && line="$(date -Iseconds) $line"
  if [ "${ARMED:-0}" = 1 ]; then printf '%s\n' "$line" >> "$OUT/offsets.txt"; else printf '%s\n' "$line" >> "$PRE/offsets.txt"; fi
}
# "CORE MEM" as nvidia-settings reads them now; less when it cannot
offsets_now() {
  timeout -k 10 "$OBS_TIMEOUT" sudo -n env DISPLAY=:0 nvidia-settings -t -q "$NVS_CORE" -q "$NVS_MEM" 2>/dev/null \
    | grep -E '^-?[0-9]+$' | head -2 | tr '\n' ' ' | sed 's/ $//'
}
set_offsets() {
  timeout -k 10 "$OBS_TIMEOUT" sudo -n env DISPLAY=:0 nvidia-settings -c :0 -a "$NVS_CORE=$1" -a "$NVS_MEM=$2" 2>&1
}
MANUAL_RESTORE="sudo env DISPLAY=:0 nvidia-settings -c :0 -a '$NVS_CORE=$BOOT_CORE' -a '$NVS_MEM=$BOOT_MEM' && bash $ROOT/bench/gpu_state.sh --expect"
# three tries of the set and its read-back, then the card's state; a failure
# of either leaves OFFSETS_NOT_RESTORED, removes RUN_COMPLETE, and the driver
# exits 3. The WARNING says what was seen: offsets that do not read back
# 100 and 800, a set that kept failing although they do, or offsets that are
# back with another part of the state wrong, named by bench/gpu_state.sh
restore_offsets() {
  [ "$OFFSETS_SET" = 1 ] || return 0
  local out rc now i head next
  for i in 1 2 3; do
    out=$(set_offsets "$BOOT_CORE" "$BOOT_MEM"); rc=$?
    now=$(offsets_now)
    [ "$rc" = 0 ] && [ "$now" = "$BOOT_CORE $BOOT_MEM" ] && break
    offsets_record "restore attempt $i: nvidia-settings -a $BOOT_CORE, $BOOT_MEM exited $rc, read back '$now': $(echo "$out" | tr '\n' ' ')"
    [ "$i" -lt 3 ] && sleep 2
  done
  head=
  next="every later run on this card is in the wrong state until this is run:"
  if [ "$rc" = 0 ] && [ "$now" = "$BOOT_CORE $BOOT_MEM" ]; then
    OFFSETS_SET=0
    offsets_record "restored: nvidia-settings -a $BOOT_CORE, $BOOT_MEM exited 0 and read back '$now'"
    # Phase K: the offsets read back alone here; the one --expect comes after the limit's restore (k_restore)
    if [ "$KZ" = 1 ]; then :
    elif timeout "$OBS_TIMEOUT" bash bench/gpu_state.sh --expect > "$OUT/gpu_state_after_restore.txt" 2>&1; then
      offsets_record "bench/gpu_state.sh --expect passed after the restore"
    else
      OFFSETS_FAILED="bench/gpu_state.sh --expect failed after the restore: $(tr '\n' ' ' < "$OUT/gpu_state_after_restore.txt")"
      head="the clock offsets read back +$BOOT_CORE / +$BOOT_MEM, but bench/gpu_state.sh --expect failed after the restore"
      head="$head, $(grep -m1 '^not as expected: ' "$OUT/gpu_state_after_restore.txt" || echo "see $OUT/gpu_state_after_restore.txt")"
      next="every later run on this card is refused until what that names is set back and this passes:"
    fi
  elif [ "$now" = "$BOOT_CORE $BOOT_MEM" ]; then
    OFFSETS_FAILED="on the last of three tries nvidia-settings -a $BOOT_CORE, $BOOT_MEM exited $rc, although the offsets read back '$now'"
    head="the clock offsets read back +$BOOT_CORE / +$BOOT_MEM, but the restore is not confirmed: $OFFSETS_FAILED"
  elif [ "$rc" != 0 ]; then
    OFFSETS_FAILED="nvidia-settings -a $BOOT_CORE, $BOOT_MEM failed three times (last exit $rc, read back '$now')"
  else
    OFFSETS_FAILED="the offsets read back '$now' after three restores, not '$BOOT_CORE $BOOT_MEM'"
  fi
  if [ -n "$OFFSETS_FAILED" ]; then
    printf '%s\n%s\n  %s\n' "$OFFSETS_FAILED" "${next^}" "$MANUAL_RESTORE" > "$OUT/OFFSETS_NOT_RESTORED"
    offsets_record "RESTORE FAILED: $OFFSETS_FAILED"
    {
      echo "################################################################################"
      echo "WARNING: ${head:-the clock offsets were NOT restored to +$BOOT_CORE / +$BOOT_MEM: $OFFSETS_FAILED}"
      echo "WARNING: $next"
      echo "  $MANUAL_RESTORE"
      echo "################################################################################"
    } >&2
  fi
}
# Phase K's restore of the limit, in the EXIT trap after the offsets' (whether or not they came
# back), with this run's servers stopped: 420 W set and waited for in all three readings
# (bench/k_power.py set --restore), then bench/gpu_state.sh --expect --limit 420 once, which needs
# the offsets as booted, the booted maximum clocks, the fan's state and 420 W read both ways.
# POWER_NOT_RESTORED when the limit does not read back or --expect names it; OFFSETS_NOT_RESTORED
# when --expect names anything else or does not finish; each holds the command to run by hand.
K_MANUAL_POWER="sudo -k nvidia-smi -i 0 -pl 420 && bash $ROOT/bench/gpu_state.sh --expect --limit 420"
k_restore() {
  local out rc named other
  # the EXIT trap wrote POWER_NOT_RESTORED at its start (or the first restore wrote its failure);
  # it is removed only once the limit reads back, so a restore that hangs or is killed leaves it
  out=$(timeout -k 10 300 python3 bench/k_power.py set 420 --run "$OUT" --label restore --restore 2>&1); rc=$?
  K_RESTORE_REFUSED=0
  [ "$rc" = 2 ] && K_RESTORE_REFUSED=1
  [ "$rc" = 0 ] || POWER_FAILED="the limit did not read back as 420 W in power.limit, enforced.power.limit and NVML's enforced limit (bench/k_power.py exited $rc: $(echo "$out" | tr '\n' ' '))"
  timeout -k 10 "$OBS_TIMEOUT" bash bench/gpu_state.sh --expect --limit 420 > "$OUT/gpu_state_after_restore.txt" 2>&1; rc=$?
  if [ "$rc" = 0 ]; then
    offsets_record "bench/gpu_state.sh --expect --limit 420 passed after the restore"
  else
    named=$(grep -m1 '^not as expected: ' "$OUT/gpu_state_after_restore.txt" | sed 's/^not as expected: //')
    offsets_record "bench/gpu_state.sh --expect --limit 420 after the restore: exit $rc: ${named:-nothing named}"
    if [[ $named == *power_limit_w=* ]]; then
      POWER_FAILED="${POWER_FAILED:+$POWER_FAILED; }bench/gpu_state.sh --expect --limit 420 names the limit: $named"
    fi
    # every item but the two readings of the limit, or an --expect that did not finish or named nothing
    other=$(tr ';' '\n' <<< "$named" | sed 's/^ *//' | grep -vE '^(enforced_)?power_limit_w=' | grep . | tr '\n' ';')
    if [ "$rc" = 124 ] || [ "$rc" = 137 ] || [ -z "$named" ] || [ -n "$other" ]; then
      OFFSETS_FAILED="${OFFSETS_FAILED:+$OFFSETS_FAILED; }bench/gpu_state.sh --expect --limit 420 after the restore: $({ [ "$rc" = 124 ] || [ "$rc" = 137 ]; } && echo "did not finish within $OBS_TIMEOUT s" || echo "exit $rc, ${other:-nothing named}")"
      printf '%s\n%s\n  %s\n' "$OFFSETS_FAILED" "Every later run on this card is refused until what that names is set back and this passes:" \
        "$MANUAL_RESTORE" >> "$OUT/OFFSETS_NOT_RESTORED"
    fi
  fi
  rm -f "$OUT/POWER_NOT_RESTORED"
  if [ -n "$POWER_FAILED" ]; then
    printf '%s\n%s\n  %s\n' "$POWER_FAILED" "The card may be left capped. By hand:" "$K_MANUAL_POWER" > "$OUT/POWER_NOT_RESTORED"
    {
      echo "################################################################################"
      echo "WARNING: the power limit was NOT restored to 420 W: $POWER_FAILED"
      echo "WARNING: by hand: $K_MANUAL_POWER"
      echo "################################################################################"
    } >&2
  fi
}
T_START=$(date '+%Y-%m-%d %H:%M:%S')
ARMED=0   # set once the preflight passes; before that the cleanup removes only the locks and its records
# a load pilot's files all carry the run's start as their time: the time each
# was written would give every arm-run's duration
pilot_flatten() {
  [ "$PILOT" != 0 ] && [ "$ARMED" = 1 ] && find "$OUT" -exec touch -h -d "$T_START" {} +
  return 0
}
cleanup() {
  # PIPE too: with stderr on a pipe whose reader is gone (`2>&1 | tee`, then
  # ^C), the first WARNING line would kill the cleanup before the locks, the
  # samplers, the kernel log and the power limit
  trap '' INT TERM HUP PIPE
  # Phase K: the marker first, before anything else the trap does; the limit's restore replaces or
  # removes it, so a trap held up anywhere before (a hung nvidia-settings) leaves it
  if [ "$ARMED" = 1 ] && [ "$KZ" = 1 ]; then
    printf '%s\n%s\n  %s\n' "the restore of 420 W began and did not finish" "The card may be left capped. By hand:" \
      "$K_MANUAL_POWER" > "$OUT/POWER_NOT_RESTORED"
  fi
  # zeroed offsets: the runner stopped where it is first, so it sends nothing
  # more, and its server, in a session of its own, so it prefills nothing more
  # once the offsets are back; then the offsets, before anything else; then
  # their TERM
  # Phase K: the same for the limit, which is set back after the offsets, whether or not they came back
  local hold=$OFFSETS_SET
  [ "$KZ" = 1 ] && hold=1
  [ "$ARMED" = 1 ] && [ "$hold" = 1 ] && [ -s "$PIDS/runner" ] && python3 "$OWN" --tree STOP "$PIDS/runner" > /dev/null 2>&1
  [ "$ARMED" = 1 ] && [ "$hold" = 1 ] && [ -e "$PIDS/servers" ] && python3 "$OWN" --file STOP "$PIDS/servers" > /dev/null 2>&1
  restore_offsets
  [ "$ARMED" = 1 ] && [ "$KZ" = 1 ] && k_restore
  local k_rows
  k_rows=$(wc -l 2>/dev/null < "$OUT/sampler/state.csv" || echo 0)
  if [ "$ARMED" = 1 ]; then
    [ -e "$PIDS/runner" ] && stop runner
    # a server the runner left: from the runner's own record of what it started
    [ -e "$PIDS/servers" ] && python3 "$OWN" --stop 10 "$PIDS/servers" >&2
    # Phase K: a restore refused for a server of the run that was neither stopped nor stuck runs
    # again now that the servers are gone
    if [ "$KZ" = 1 ] && [ "$K_RESTORE_REFUSED" = 1 ]; then
      offsets_record "the limit's restore was refused for a server of the run; again, with the servers ended"
      POWER_FAILED=
      k_restore
      k_rows=$(wc -l 2>/dev/null < "$OUT/sampler/state.csv" || echo 0)
    fi
    [ -e "$PIDS/host" ] && stop host
    [ -e "$PIDS/tele" ] && stop tele
    # Phase K: the energy sampler last, so that its record shows the restored limit: a row written
    # after the restore is waited for (3 s at most), then it is stopped
    if [ -e "$PIDS/ksampler" ]; then
      for i in $(seq 1 30); do [ "$(wc -l 2>/dev/null < "$OUT/sampler/state.csv" || echo 0)" -gt "$k_rows" ] && break; sleep 0.1; done
      stop ksampler
    fi
    # the leak check: any process a record here names that still runs
    if ! left=$(python3 "$OWN" --living "$PIDS"/* "$PIDS"/.stopped/* 2>&1); then
      echo "cleanup: still running after the cleanup: $left" >&2
      echo "$left" > "$OUT/LEAKED.txt"
    fi
    # every observation here is bounded: a cleanup that hangs keeps the locks
    timeout "$OBS_TIMEOUT" sudo -n journalctl -k --since "$T_START" --no-pager -o short-iso > "$OUT/kernel.log" 2>&1 \
      || echo "KERNEL LOG UNAVAILABLE" > "$OUT/kernel.log"
    timeout "$OBS_TIMEOUT" bash bench/gpu_state.sh > "$OUT/gpu_state_end.txt" 2>&1
    # process names only: other users' command lines stay out of the record
    timeout "$OBS_TIMEOUT" ps -eo pid,ppid,etimes,pcpu,comm > "$OUT/ps_end.txt" 2>&1
    # the same rule over the two snapshots and the host now, names only
    timeout "$OBS_TIMEOUT" python3 bench/quiet_host.py --driver $$ --end "$OUT/ps_start.txt" "$OUT/ps_end.txt" \
      > "$OUT/HOST_ACTIVITY.txt" 2>&1
    [ $? -le 1 ] || echo "the check of the host's activity at the end did not complete" >> "$OUT/HOST_ACTIVITY.txt"
    # Phase K set it back and checked it (k_restore)
    [ "$KZ" = 1 ] || timeout "$OBS_TIMEOUT" sudo -n nvidia-smi -i 0 -pl 420 >/dev/null 2>&1
    # Phase K's load pilot: the mechanism's checks read from the traces, kept as counts and outcomes
    # (k_mechanism.json); then the traces and every timed record go (bench/k_control.py)
    if [ "$PILOT" = load-k1 ]; then
      timeout 600 python3 bench/k_control.py --mechanism "$OUT" > "$OUT/k_mechanism.txt" 2>&1 \
        || echo "bench/k_control.py --mechanism exited $?" >> "$OUT/k_mechanism.txt"
      rm -rf "$OUT/sampler" "$OUT"/k1_*/k "$OUT/power.txt" "$OUT/sampler.console"
    fi
    pilot_flatten
  fi
  rm -rf "$PRE"
  for T in "${TAKEN[@]}"; do rm -f "$T"; done
  if [ -n "$OFFSETS_FAILED" ] || [ -n "$POWER_FAILED" ]; then
    rm -f "$OUT/RUN_COMPLETE"
    exit 3
  fi
}
# a run stopped by a signal says so in its directory, as every stopped run does
on_signal() {
  trap '' PIPE
  echo "stopped by signal $1" >&2
  [ "$ARMED" = 1 ] && printf 'stopped by signal %s\n' "$1" >> "$OUT/STOPPED.txt"
  exit "$2"
}
trap cleanup EXIT
trap 'on_signal SIGINT 130' INT
trap 'on_signal SIGTERM 143' TERM
trap 'on_signal SIGHUP 129' HUP
# a write to a pipe nobody reads (only tee died) stops the run as a signal; a
# handler, not an ignore, so the children started later keep the default
trap 'on_signal SIGPIPE 141' PIPE

ver=$("$SERVER" --version 2>&1)
case "$ver" in *"commit $PIN"*) ;; *) die "llama-server is not commit $PIN: $ver" ;; esac
# Phase H: both builds, each as its record says (bench/H_HARNESS.md, item 10). The
# #33778 clone reads the main clone's objects through its alternates, and that clone
# is a partial clone of GitHub's: neither git command may write there or fetch.
if [ "$QZ" = 1 ]; then
  # Phase N: the one build, as its record says (bench/N_HARNESS.md, item 1): the binary's version
  # line, the clone's commit and tree with nothing modified, and every file against its sha256
  nb() { python3 bench/n_builds.py --record-sha "$HREC_SHA" "$@"; }
  H_VC=$(nb get version_commit 2>&1) || die "bench/n_builds.py: $H_VC"
  H_COMMIT=$(nb get commit 2>&1) || die "bench/n_builds.py: $H_COMMIT"
  H_CLONE=$(nb get clone 2>&1) || die "bench/n_builds.py: $H_CLONE"
  H_TREE=$(nb get tree 2>&1) || die "bench/n_builds.py: $H_TREE"
  # bench/n_builds.py has refused a record whose commit is not analysis/n_predictions.py's or
  # whose tree is not the section's ($N_TREE)
  hver=$("$H_ALT" --version 2>&1)
  case "$hver" in *"commit $H_VC"*) ;; *) die "Phase N's llama-server is not commit $H_VC: $hver" ;; esac
  htree=$(GIT_OPTIONAL_LOCKS=0 GIT_NO_LAZY_FETCH=1 git -C "$H_CLONE" rev-parse 'HEAD^{tree}' 2>&1) \
    || die "git rev-parse in the build's clone $H_CLONE failed: $htree"
  [ "$htree" = "$H_TREE" ] || die "the build's clone's tree is $htree, not the registered $H_TREE"
  hhead=$(GIT_OPTIONAL_LOCKS=0 GIT_NO_LAZY_FETCH=1 git -C "$H_CLONE" rev-parse HEAD 2>&1) \
    || die "git rev-parse in the build's clone $H_CLONE failed: $hhead"
  [ "$hhead" = "$H_COMMIT" ] || die "the build's clone's HEAD is $hhead, not the record's $H_COMMIT"
  hstat=$(GIT_OPTIONAL_LOCKS=0 GIT_NO_LAZY_FETCH=1 git -C "$H_CLONE" status --porcelain 2>&1) \
    || die "git status in the build's clone $H_CLONE failed: $(echo "$hstat" | tr '\n' ' ')"
  [ -z "$hstat" ] || die "the build's clone has modified or untracked files: $(echo "$hstat" | head -5 | tr '\n' ' ')"
  nb check-files > "$PRE/n_builds_check.txt" 2>&1 \
    || die "a file of Phase N's build is not its record's: $(tr '\n' ' ' < "$PRE/n_builds_check.txt")"
elif [ "$HZ" = 1 ]; then
  hb() { python3 bench/h_builds.py --record-sha "$HREC_SHA" "$@"; }
  # the stock binary is this checkout's (bench/h_builds.py's stock directory); the runner and
  # bench/d_argv_check.py hold each arm's binary to it. Its version names PIN, checked above.
  H_STOCK_VC=$(hb get stock version_commit 2>&1) || die "bench/h_builds.py: $H_STOCK_VC"
  [ "$H_STOCK_VC" = "$PIN" ] || die "the record's stock build is commit $H_STOCK_VC, not $PIN"
  H_VC=$(hb get pr33778 version_commit 2>&1) || die "bench/h_builds.py: $H_VC"
  H_COMMIT=$(hb get pr33778 commit 2>&1) || die "bench/h_builds.py: $H_COMMIT"
  H_CLONE=$(hb get pr33778 clone 2>&1) || die "bench/h_builds.py: $H_CLONE"
  H_TREE=$(hb get pr33778 tree 2>&1) || die "bench/h_builds.py: $H_TREE"
  hver=$("$H_ALT" --version 2>&1)
  case "$hver" in *"commit $H_VC"*) ;; *) die "the #33778 llama-server is not commit $H_VC: $hver" ;; esac
  htree=$(GIT_OPTIONAL_LOCKS=0 GIT_NO_LAZY_FETCH=1 git -C "$H_CLONE" rev-parse 'HEAD^{tree}' 2>&1) \
    || die "git rev-parse in the #33778 clone $H_CLONE failed: $htree"
  [ "$htree" = "$H_TREE" ] || die "the #33778 clone's tree is $htree, not the registered $H_TREE"
  hhead=$(GIT_OPTIONAL_LOCKS=0 GIT_NO_LAZY_FETCH=1 git -C "$H_CLONE" rev-parse HEAD 2>&1) \
    || die "git rev-parse in the #33778 clone $H_CLONE failed: $hhead"
  [ "$hhead" = "$H_COMMIT" ] || die "the #33778 clone's HEAD is $hhead, not the record's $H_COMMIT"
  hstat=$(GIT_OPTIONAL_LOCKS=0 GIT_NO_LAZY_FETCH=1 git -C "$H_CLONE" status --porcelain 2>&1) \
    || die "git status in the #33778 clone $H_CLONE failed: $(echo "$hstat" | tr '\n' ' ')"
  [ -z "$hstat" ] || die "the #33778 clone has modified or untracked files: $(echo "$hstat" | head -5 | tr '\n' ' ')"
  # every file the record lists, for both builds, against its sha256, and every symlink against its target
  hb check-files > "$PRE/h_builds_check.txt" 2>&1 \
    || die "a file of the two builds is not its record's: $(tr '\n' ' ' < "$PRE/h_builds_check.txt")"
fi
# each split against the size and sha256 the registration lists for it
# (PREREGISTRATION.md, "Host and build"), not only against its own record; Phase K
# neither needs nor reads the old first file, and checks the new file's two below
for f in "$M" "$M2"; do
  [ "$KZ" = 1 ] && continue
  [ "$QZ" = 1 ] && continue
  part=${f##*UD-IQ4_XS}
  reg=$(grep -E "^\s*- \`${part}\` [0-9,]+ bytes, \`[0-9a-f]{64}\`" PREREGISTRATION.md | head -1)
  want_sha=$(echo "$reg" | grep -oE '[0-9a-f]{64}')
  want_size=$(echo "$reg" | grep -oE '[0-9,]+ bytes' | tr -d ', bytes')
  [ -n "$want_sha" ] && [ -n "$want_size" ] || die "PREREGISTRATION.md lists no size and sha256 for $part"
  [ "$(cut -d' ' -f1 "$f.sha256ok" 2>/dev/null)" = "$want_sha" ] \
    || die "$f has no sha256 record from fetch_quant.sh matching the registered $want_sha"
  [ "$(stat -L -c %s "$f" 2>/dev/null)" = "$want_size" ] || die "$f is not the registered $want_size bytes"
done
# Phase R's load pilot: only while the earlier ones under results/pilot leave room for one, read again from
# their records before this pilot's directory is made (bench/r_control.py --may-pilot); and only on a tree
# with no tracked file modified, which a pilot that admits a run must be
if [ "$PILOT" = load-r1 ]; then
  [ -z "$(git status --porcelain --untracked-files=no)" ] \
    || die "tracked files are modified: a load pilot run now would admit no run"
  python3 bench/r_control.py --may-pilot results/pilot > "$PRE/r_may_pilot.txt" 2>&1 \
    || die "no further Phase R load pilot may run: $(tr '\n' ' ' < "$PRE/r_may_pilot.txt")"
fi
# Phase S's load pilot the same way, by bench/s_control.py; Phase V's by bench/v_control.py
if [ "$PILOT" = "$SPIL" ]; then
  [ -z "$(git status --porcelain --untracked-files=no)" ] \
    || die "tracked files are modified: a Phase $SL load pilot run now would admit no run"
  python3 bench/${SP}_control.py --may-pilot "$ROOT/results/pilot" > "$PRE/${SP}_may_pilot.txt" 2>&1 \
    || die "no further Phase $SL load pilot may run: $(tr '\n' ' ' < "$PRE/${SP}_may_pilot.txt")"
fi
if [ "$RUN" = d1 ] || [ "$PILOT" = load ]; then
  [ -n "$DRAFT_SHA" ] && [ -n "$DRAFT_BYTES" ] || die "bench/fetch_drafter.sh pins no hash or size"
  [ "$(cut -d' ' -f1 "$DRAFT.sha256ok" 2>/dev/null)" = "$DRAFT_SHA" ] \
    || die "$DRAFT has no sha256 record from bench/fetch_drafter.sh matching $DRAFT_SHA"
  [ "$(stat -L -c %s "$DRAFT" 2>/dev/null)" = "$DRAFT_BYTES" ] || die "$DRAFT is not $DRAFT_BYTES bytes"
fi
apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader) || die "nvidia-smi failed"
[ -z "$(echo "$apps" | grep -v '^$')" ] || die "the card has compute processes: $apps"
pl=$(nvidia-smi --query-gpu=power.limit --format=csv,noheader,nounits | head -1) || die "nvidia-smi failed"
[ "${pl%.*}" -eq 420 ] || die "power limit is $pl W, not 420"
load=$(cut -d' ' -f1 /proc/loadavg)
awk -v l="$load" 'BEGIN{exit !(l < 1.0)}' || die "load average is $load"
python3 bench/own_signal.py --any-named llama-server > /dev/null || die "a llama-server is running"
ss -ltn "sport = :$BENCH_PORT" | grep -q LISTEN && die "port $BENCH_PORT is in use"
# nothing outside this driver's tree waits in a loop (bench/quiet_host.py): two
# such loops ran through A2 and all of Phase D, in ps_start.txt, read by nobody;
# their command lines go to this console only, never to a file
quiet=$(timeout "$OBS_TIMEOUT" python3 bench/quiet_host.py --driver $$ 2>&1 < /dev/null)
[ $? = 0 ] || die "the host is not quiet, outside this driver: $(echo "$quiet" | sed 's/$/;/' | tr '\n' ' ')"
# Phases M and I (its revision): both model files hashed whole against the registered
# sha256 before any server starts, the old file's splits against "Host and build", the
# new first split against the phase's section, and the new directory's second split a
# hard link to the old one (bench/m_models.py; nothing cached, each file's time printed).
# After the load average and the quiet host are read: the hash's three threads, reading
# 52.5 GB mostly from disk on a 31 GB host, raise the load past the 1.0 that check refuses
if [ "$RZ" = 1 ]; then
  # Phase R: the earlier file and the new one share their splits' names, so each path's bytes are what
  # tells them apart, and the runner compares neither: both first splits and the second split under both
  # directories against the sha256 and size Phase R's section gives, hashed whole, and the two second
  # splits one file (bench/R_HARNESS.md)
  # r_fetched FILE SHA256 BY: the fetch script's check file beside FILE names the registered sha256
  r_fetched() {
    [ "$(cut -d' ' -f1 "$1.sha256ok" 2>/dev/null)" = "$2" ] || die "$1 has no check file from $3 matching the registered $2"
  }
  r_fetched "$M_OLD" "$R_OLD_SHA" fetch_quant.sh
  r_fetched "$M_OLD2" "$R_OLD2_SHA" fetch_quant.sh
  r_fetched "$M_NEW" "$M_NEW_SHA" bench/fetch_mtp1207.py
  R_ARGS=(--file "$M_OLD" "$R_OLD_SHA" "$R_OLD_BYTES" --file "$M_OLD2" "$R_OLD2_SHA" "$R_OLD2_BYTES"
          --file "$M_NEW2" "$K_SECOND_SHA" "$K_SECOND_BYTES" --file "$M_NEW" "$M_NEW_SHA" "$M_NEW_BYTES"
          --link "$M_NEW2" "$M_OLD2")
  python3 bench/m_models.py "${R_ARGS[@]}" > "$PRE/m_models_check.txt" 2>&1 \
    || die "Phase R's model files are not the registered ones: $(grep REFUSED "$PRE/m_models_check.txt" | tr '\n' ' ')"
elif [ "$QZ" = 1 ]; then
  # Phase N: Qwen4's file and its second file as Phase K checks them, and Qwen3.6's file, each
  # against the sha256 and size Phase N's section gives, hashed whole (bench/N_HARNESS.md, item 2)
  if [ "$(cut -d' ' -f1 "$M_NEW.sha256ok" 2>/dev/null)" != "$M_NEW_SHA" ]; then
    die "$M_NEW has no check file from bench/fetch_mtp1207.py matching the registered $M_NEW_SHA"
  fi
  M_ARGS=(--file "$M_NEW" "$M_NEW_SHA" "$M_NEW_BYTES" --file "$M_NEW2" "$K_SECOND_SHA" "$K_SECOND_BYTES")
  # Phases P and Q run Qwen4's file alone: Qwen3.6's is neither needed nor read
  [ "$ONE4" = 1 ] || M_ARGS+=(--file "$N_Q36" "$N_Q36_SHA" "$N_Q36_BYTES")
  if ! python3 bench/m_models.py "${M_ARGS[@]}" > "$PRE/m_models_check.txt" 2>&1; then
    die "the model files are not the registered ones: $(grep REFUSED "$PRE/m_models_check.txt" | tr '\n' ' ')"
  fi
elif [ "$KZ" = 1 ]; then
  # Phase K: the new file and its second file, each against the sha256 and size Phase K's section
  # gives, hashed whole; the old first file is not required
  if [ "$(cut -d' ' -f1 "$M_NEW.sha256ok" 2>/dev/null)" != "$M_NEW_SHA" ]; then
    die "$M_NEW has no check file from bench/fetch_mtp1207.py matching the registered $M_NEW_SHA"
  fi
  M_ARGS=(--file "$M_NEW" "$M_NEW_SHA" "$M_NEW_BYTES" --file "$M_NEW2" "$K_SECOND_SHA" "$K_SECOND_BYTES")
  if ! python3 bench/m_models.py "${M_ARGS[@]}" > "$PRE/m_models_check.txt" 2>&1; then
    die "the model files are not the registered ones: $(grep REFUSED "$PRE/m_models_check.txt" | tr '\n' ' ')"
  fi
elif [ "$NZ" = 1 ]; then
  M_ARGS=()
  M_NEW2=${M_NEW/00001-of-00002/00002-of-00002}
  for f in "$M" "$M2"; do
    part=${f##*UD-IQ4_XS}
    mreg=$(grep -E "^\s*- \`${part}\` [0-9,]+ bytes, \`[0-9a-f]{64}\`" PREREGISTRATION.md | head -1)
    M_ARGS+=(--file "$f" "$(echo "$mreg" | grep -oE '[0-9a-f]{64}')" "$(echo "$mreg" | grep -oE '[0-9,]+ bytes' | tr -d ', bytes')")
  done
  # the new directory's second split: the old one's sha256 and size, and the same file (one inode)
  M_ARGS+=(--file "$M_NEW2" "${M_ARGS[6]}" "${M_ARGS[7]}")
  [ "$(cut -d' ' -f1 "$M_NEW.sha256ok" 2>/dev/null)" = "$M_NEW_SHA" ] \
    || die "$M_NEW has no check file from bench/fetch_mtp1207.py matching the registered $M_NEW_SHA"
  M_ARGS+=(--file "$M_NEW" "$M_NEW_SHA" "$M_NEW_BYTES" --link "$M_NEW2" "$M2")
  python3 bench/m_models.py "${M_ARGS[@]}" > "$PRE/m_models_check.txt" 2>&1 \
    || die "the model files are not the registered ones: $(grep REFUSED "$PRE/m_models_check.txt" | tr '\n' ' ')"
fi
# a refusal prints the suite's output to the console and names the tests that
# failed (the preflight directory is removed on a refusal); a passing suite's
# output is kept with the run. On 2026-12-07 one failure that seven reruns did
# not reproduce left nothing to read.
# The whole suite, not a list of modules, so that a test file added later is not
# left out (tests/ is a package for it: Python 3.13's discover refuses a start
# directory that is not importable).
python3 -m unittest discover -q -s tests -t . > "$PRE/preflight_tests.txt" 2>&1 \
  || { cat "$PRE/preflight_tests.txt" >&2; false; } \
  || die "the runner's tests do not pass: $(grep -E '^(FAIL|ERROR):' "$PRE/preflight_tests.txt" | tr '\n' ' ')"
# Phase G's prompts, rebuilt and compared with the manifest byte for byte,
# before the argv check reads them; the memory fallback's (G_CTX 122880 or
# 114688) with their own manifest and files, and compared with the registered
# manifest below the top level
# Phase H's prompts the same way: chosen again from the three sources the operator
# placed in bench/h_build/sources/ (gitignored) and compared with the committed file
if [ "$JZ" = 1 ]; then
  # Phase J: Phase G's prompts at its context, the fallback's with their own manifest and files
  J_CHECK="python3 bench/g_prompts.py check --offline --ctx $J_CTX"
  $J_CHECK > "$PRE/g_prompts_check.txt" 2>&1 \
    || die "$J_CHECK fails: $(tail -5 "$PRE/g_prompts_check.txt" | tr '\n' ' ')"
elif [ "$HZ" = 1 ]; then
  python3 bench/h_prompts.py check --offline > "$PRE/h_prompts_check.txt" 2>&1 \
    || die "python3 bench/h_prompts.py check --offline fails: $(tail -5 "$PRE/h_prompts_check.txt" | tr '\n' ' ')"
elif [ "$ZERO" = 1 ]; then
  G_CHECK="python3 bench/g_prompts.py check --offline"
  [ "$G_CTX" = 131072 ] || G_CHECK="$G_CHECK --ctx $G_CTX"
  $G_CHECK > "$PRE/g_prompts_check.txt" 2>&1 \
    || die "$G_CHECK fails: $(tail -5 "$PRE/g_prompts_check.txt" | tr '\n' ' ')"
fi
# Phase S's prompts chosen again from the same sources and compared with the committed file; the load pilot's,
# Phase H's, are checked above
if [ "$SZ" = 1 ]; then
  python3 bench/${SP}_prompts.py check --offline > "$PRE/${SP}_prompts_check.txt" 2>&1 \
    || die "python3 bench/${SP}_prompts.py check --offline fails: $(tail -5 "$PRE/${SP}_prompts_check.txt" | tr '\n' ' ')"
fi
# every arm's argv as the runner would start it, from this environment, against
# what analysis/d_report.py requires of a counted arm-run; nothing is started
if [ "$RZ" = 1 ]; then
  # r1's: the twelve arms, the baseline and depth-2 arm of each condition as Phase P's, both depth-1 arms
  # with --spec-draft-n-max 1, -m the file the arm's name says, every flag one the build's --help lists;
  # the sub-blocks the registered squares and the planning output's
  python3 bench/d_argv_check.py --r1 "$LOAD_R1" > "$PRE/argv_check.txt" 2>&1 \
    || die "an arm's server argv is not the one Phase R registers: $(tr '\n' ' ' < "$PRE/argv_check.txt")"
  python3 bench/r_plan.py blocks > "$PRE/r_blocks.txt" 2>&1 \
    || die "Phase R's sub-blocks are not the registered ones: $(tr '\n' ' ' < "$PRE/r_blocks.txt")"
elif [ "$SZ" = 1 ]; then
  # s1's: the sixteen arms, each condition's baseline and depth-2 arm as Phase P's, its depth-1 and depth-3
  # arms with --spec-draft-n-max 1 and 3, -m the new file, every flag one the build's --help lists; the
  # sub-blocks the registered squares and the planning output's. The pilot's under its BENCH_LOAD_PILOT=on,
  # with which the runner reads Phase H's prompt file
  S_CHECK_ENV=()
  [ "$PILOT" = "$SPIL" ] && S_CHECK_ENV=(BENCH_LOAD_PILOT=on)
  env "${S_CHECK_ENV[@]}" python3 bench/d_argv_check.py --$SRUN "$LOAD_S1" > "$PRE/argv_check.txt" 2>&1 \
    || die "an arm's server argv is not the one Phase $SL registers: $(tr '\n' ' ' < "$PRE/argv_check.txt")"
  python3 bench/${SP}_plan.py blocks > "$PRE/${SP}_blocks.txt" 2>&1 \
    || die "Phase $SL's sub-blocks are not the registered ones: $(tr '\n' ' ' < "$PRE/${SP}_blocks.txt")"
elif [ "$QQ" = 1 ]; then
  # q1's: the design's arms, each one's argv Phase N's of its Qwen4 arm at its depth, `-prob` with
  # --spec-draft-sampling probabilistic, -m Qwen4's file, every flag one the build's --help lists, and no
  # environment beyond the runner's but LLAMA_TRACE=1 in the load pilot; the design's blocks the seed's square
  # the load pilot's check under its own setting, which gives every server LLAMA_TRACE=1
  Q_CHECK_ENV=()
  [ "$PILOT" = load-q1 ] && Q_CHECK_ENV=(BENCH_LOAD_PILOT=on)
  env "${Q_CHECK_ENV[@]}" python3 bench/d_argv_check.py --q1 "$LOAD_Q1" > "$PRE/argv_check.txt" 2>&1 \
    || die "an arm's server argv is not the one Phase Q registers: $(tr '\n' ' ' < "$PRE/argv_check.txt")"
  python3 bench/q_plan.py blocks "$Q_DESIGN" > "$PRE/q_blocks.txt" 2>&1 \
    || die "Phase Q's blocks are not the registered ones: $(tr '\n' ' ' < "$PRE/q_blocks.txt")"
elif [ "$PZ" = 1 ]; then
  # p1's: the eight arms, each one's argv Phase N's of its Qwen4 arm with --parallel N -cb and
  # -c 16384N at N in flight, -m Qwen4's file, every flag one the build's --help lists; the blocks
  # the planning output's
  python3 bench/d_argv_check.py --p1 "$LOAD_P1" > "$PRE/argv_check.txt" 2>&1 \
    || die "an arm's server argv is not the one Phase P registers: $(tr '\n' ' ' < "$PRE/argv_check.txt")"
  python3 bench/p_plan.py blocks > "$PRE/p_blocks.txt" 2>&1 \
    || die "Phase P's blocks are not the registered ones: $(tr '\n' ' ' < "$PRE/p_blocks.txt")"
elif [ "$QZ" = 1 ]; then
  # n1's: the six arms, each one's argv the report's and the one Phase N's section states, -m its
  # own model's file, every flag one the build's --help lists
  python3 bench/d_argv_check.py --n1 "$LOAD_N1" > "$PRE/argv_check.txt" 2>&1 \
    || die "an arm's server argv is not the one Phase N registers: $(tr '\n' ' ' < "$PRE/argv_check.txt")"
  python3 bench/n_plan.py blocks > "$PRE/n_blocks.txt" 2>&1 \
    || die "Phase N's blocks are not the registered ones: $(tr '\n' ' ' < "$PRE/n_blocks.txt")"
elif [ "$KZ" = 1 ]; then
  # k1's: m1's check on the new file alone, the four arms, depth 3 Phase H's depth-2 argv with
  # --spec-draft-n-max 3
  python3 bench/d_argv_check.py --k1 "$LOAD_K1" > "$PRE/argv_check.txt" 2>&1 \
    || die "an arm's server argv is not the one Phase K registers: $(tr '\n' ' ' < "$PRE/argv_check.txt")"
elif [ "$JZ" = 1 ]; then
  # j1's: Phase G's argv at J_CTX on the #33778 binary, -m each arm's file, depth 3 Phase G's depth 2's
  if [ "$PILOT" = load-j1 ]; then J_ARMS=$LOAD_J1; else J_ARMS=$ARMS; fi
  python3 bench/d_argv_check.py --j1 "$J_CTX" "$J_ARMS" > "$PRE/argv_check.txt" 2>&1 \
    || die "an arm's server argv is not the one Phase J registers: $(tr '\n' ' ' < "$PRE/argv_check.txt")"
elif [ "$MZ" = 1 ]; then
  # m1's: h1's check, the -mtp1207 arm read by analysis/d_report.py's rule, -m its file
  if [ "$PILOT" = load-m1 ]; then M_ARMS=$LOAD_M1; else M_ARMS=$ARMS; fi
  python3 bench/d_argv_check.py --m1 "$M_ARMS" > "$PRE/argv_check.txt" 2>&1 \
    || die "an arm's server argv is not the one Phase M registers: $(tr '\n' ' ' < "$PRE/argv_check.txt")"
elif [ "$IZ" = 1 ]; then
  # i1's: h1's check, the -nostream arm read by analysis/d_report.py's rule
  if [ "$PILOT" = load-i1 ]; then I_ARMS=$LOAD_I1; else I_ARMS=$ARMS; fi
  python3 bench/d_argv_check.py --i1 "$I_ARMS" > "$PRE/argv_check.txt" 2>&1 \
    || die "an arm's server argv is not the one Phase I registers: $(tr '\n' ' ' < "$PRE/argv_check.txt")"
elif [ "$HZ" = 1 ]; then
  # h1's: Phase A's argv for each arm's base, with the binary of its own build
  if [ "$PILOT" = load-h1 ]; then H_ARMS=$LOAD_H1; else H_ARMS=$ARMS; fi
  python3 bench/d_argv_check.py --h1 "$H_ARMS" > "$PRE/argv_check.txt" 2>&1 \
    || die "an arm's server argv is not the one Phase H registers: $(tr '\n' ' ' < "$PRE/argv_check.txt")"
elif [ "$ZERO" = 1 ]; then
  # g1's: -c G_CTX -ctk f16 -ctv f16 and no -ub or -b
  if [ "$PILOT" = load-g1 ]; then G_ARMS=$LOAD_G1; else G_ARMS=$ARMS; fi
  python3 bench/d_argv_check.py --g1-ctx "$G_CTX" "$G_ARMS" > "$PRE/argv_check.txt" 2>&1 \
    || die "an arm's server argv is not the one Phase G registers: $(tr '\n' ' ' < "$PRE/argv_check.txt")"
elif [ "$PILOT" = load ]; then
  env MODEL_DRAFT="$DRAFT" python3 bench/d_argv_check.py "$LOAD_ON" > "$PRE/argv_check.txt" 2>&1 \
    && env BENCH_THINK=off BENCH_HARDCAP_SUFFIX=-cap python3 bench/d_argv_check.py "$LOAD_OFF" >> "$PRE/argv_check.txt" 2>&1 \
    || die "an arm's server argv is not the one analysis/d_report.py requires: $(tr '\n' ' ' < "$PRE/argv_check.txt")"
elif [ "$PILOT" = load-e1 ]; then
  python3 bench/d_argv_check.py "$LOAD_E1" > "$PRE/argv_check.txt" 2>&1 \
    || die "an arm's server argv is not the one analysis/d_report.py requires: $(tr '\n' ' ' < "$PRE/argv_check.txt")"
elif [ "$PILOT" = load-f1 ]; then
  # the argv and environment each arm will have in f1, at -lv 4; the pilot's own
  # -lv 5 and debug variables are checked from its records by bench/f_control.py
  python3 bench/d_argv_check.py "$LOAD_F1" > "$PRE/argv_check.txt" 2>&1 \
    || die "an arm's server argv is not the one analysis/d_report.py requires: $(tr '\n' ' ' < "$PRE/argv_check.txt")"
else
  python3 bench/d_argv_check.py "$ARMS" > "$PRE/argv_check.txt" 2>&1 \
    || die "an arm's server argv is not the one analysis/d_report.py requires: $(tr '\n' ' ' < "$PRE/argv_check.txt")"
fi
# Phase E runs only after its load pilot's positive control passed on this very
# tree: the newest results/pilot/eload_*, or the one E_PILOT names, checked
# again from its records (bench/e_control.py --require)
EPILOT=
if [ "$RUN" = e1 ]; then
  EPILOT=${E_PILOT:-$(ls -d "$ROOT"/results/pilot/eload_* 2>/dev/null | sort | tail -1)}
  [ -n "$EPILOT" ] || die "no Phase E load pilot: run D_PILOT=load-e1 and bench/e_control.py on it first"
  head_sha=$(git rev-parse HEAD 2>/dev/null) || die "not a git checkout: the control's commit cannot be compared"
  [ -z "$(git status --porcelain --untracked-files=no)" ] \
    || die "tracked files are modified: the control's commit would not describe this tree"
  python3 bench/e_control.py --require "$EPILOT" --commit "$head_sha" > "$PRE/e_control_check.txt" 2>&1 \
    || die "the positive control does not let Phase E run: $(tr '\n' ' ' < "$PRE/e_control_check.txt")"
fi
# and Phase F only after its own: the newest results/pilot/fload_*, or the one
# F_PILOT names (bench/f_control.py --require)
FPILOT=
if [ "$RUN" = f1 ]; then
  FPILOT=${F_PILOT:-$(ls -d "$ROOT"/results/pilot/fload_* 2>/dev/null | sort | tail -1)}
  [ -n "$FPILOT" ] || die "no Phase F load pilot: run D_PILOT=load-f1 and bench/f_control.py on it first"
  head_sha=$(git rev-parse HEAD 2>/dev/null) || die "not a git checkout: the control's commit cannot be compared"
  [ -z "$(git status --porcelain --untracked-files=no)" ] \
    || die "tracked files are modified: the control's commit would not describe this tree"
  python3 bench/f_control.py --require "$FPILOT" --commit "$head_sha" > "$PRE/f_control_check.txt" 2>&1 \
    || die "the positive control does not let Phase F run: $(tr '\n' ' ' < "$PRE/f_control_check.txt")"
fi
# and Phase G only after its own: the newest results/pilot/gload_*, or the one
# G_PILOT names (bench/g_control.py --require), at this run's -c
GPILOT=
if [ "$RUN" = g1 ]; then
  GPILOT=${G_PILOT:-$(ls -d "$ROOT"/results/pilot/gload_* 2>/dev/null | sort | tail -1)}
  [ -n "$GPILOT" ] || die "no Phase G load pilot: run D_PILOT=load-g1 and bench/g_control.py on it first"
  g_head=$(git rev-parse HEAD 2>/dev/null) || die "not a git checkout: the control's commit cannot be compared"
  [ -z "$(git status --porcelain --untracked-files=no)" ] \
    || die "tracked files are modified: the control's commit would not describe this tree"
  # the pilot's commit is HEAD, or an ancestor whose tree differs from HEAD's in
  # PREREGISTRATION.md alone (its addendum); the pass line, which env.txt keeps,
  # names both commits
  python3 bench/g_control.py --require "$GPILOT" --commit "$g_head" --ctx "$G_CTX" > "$PRE/g_control_check.txt" 2>&1 \
    || die "the positive control does not let Phase G run: $(tr '\n' ' ' < "$PRE/g_control_check.txt")"
fi
# and Phase H only after its own: the newest results/pilot/hload_*, or the one
# H_PILOT names (bench/h_control.py --require), by g1's rule for the pilot's commit
HPILOT=
if [ "$RUN" = h1 ]; then
  HPILOT=${H_PILOT:-$(ls -d "$ROOT"/results/pilot/hload_* 2>/dev/null | sort | tail -1)}
  [ -n "$HPILOT" ] || die "no Phase H load pilot: run D_PILOT=load-h1 and bench/h_control.py on it first"
  h_head=$(git rev-parse HEAD 2>/dev/null) || die "not a git checkout: the control's commit cannot be compared"
  [ -z "$(git status --porcelain --untracked-files=no)" ] \
    || die "tracked files are modified: the control's commit would not describe this tree"
  python3 bench/h_control.py --require "$HPILOT" --commit "$h_head" > "$PRE/h_control_check.txt" 2>&1 \
    || die "the positive control does not let Phase H run: $(tr '\n' ' ' < "$PRE/h_control_check.txt")"
fi
# and Phase I only after its own: the newest results/pilot/iload_*, or the one
# I_PILOT names (bench/i_control.py --require), by g1's rule for the pilot's commit
IPILOT=
if [ "$RUN" = i1 ]; then
  IPILOT=${I_PILOT:-$(ls -d "$ROOT"/results/pilot/iload_* 2>/dev/null | sort | tail -1)}
  [ -n "$IPILOT" ] || die "no Phase I load pilot: run D_PILOT=load-i1 and bench/i_control.py on it first"
  i_head=$(git rev-parse HEAD 2>/dev/null) || die "not a git checkout: the control's commit cannot be compared"
  [ -z "$(git status --porcelain --untracked-files=no)" ] \
    || die "tracked files are modified: the control's commit would not describe this tree"
  python3 bench/i_control.py --require "$IPILOT" --commit "$i_head" > "$PRE/i_control_check.txt" 2>&1 \
    || die "the load pilot's control does not let Phase I run: $(tr '\n' ' ' < "$PRE/i_control_check.txt")"
fi
# and Phase N only after its own: the newest results/pilot/nload_*, or the one
# N_PILOT names (bench/n_control.py --require), by g1's rule for the pilot's commit
NPILOT=
if [ "$RUN" = n1 ]; then
  NPILOT=${N_PILOT:-$(ls -d "$ROOT"/results/pilot/nload_* 2>/dev/null | sort | tail -1)}
  [ -n "$NPILOT" ] || die "no Phase N load pilot: run D_PILOT=load-n1 and bench/n_control.py on it first"
  n_head=$(git rev-parse HEAD 2>/dev/null) || die "not a git checkout: the control's commit cannot be compared"
  [ -z "$(git status --porcelain --untracked-files=no)" ] \
    || die "tracked files are modified: the control's commit would not describe this tree"
  python3 bench/n_control.py --require "$NPILOT" --commit "$n_head" > "$PRE/n_control_check.txt" 2>&1 \
    || die "the load pilot's control does not let Phase N run: $(tr '\n' ' ' < "$PRE/n_control_check.txt")"
fi
# and Phase P only after its own: the newest results/pilot/pload_*, or the one
# P_PILOT names (bench/p_control.py --require), by g1's rule for the pilot's commit
PPILOT=
if [ "$RUN" = p1 ]; then
  PPILOT=${P_PILOT:-$(ls -d "$ROOT"/results/pilot/pload_* 2>/dev/null | sort | tail -1)}
  [ -n "$PPILOT" ] || die "no Phase P load pilot: run D_PILOT=load-p1 and bench/p_control.py on it first"
  p_head=$(git rev-parse HEAD 2>/dev/null) || die "not a git checkout: the control's commit cannot be compared"
  [ -z "$(git status --porcelain --untracked-files=no)" ] \
    || die "tracked files are modified: the control's commit would not describe this tree"
  python3 bench/p_control.py --require "$PPILOT" --commit "$p_head" > "$PRE/p_control_check.txt" 2>&1 \
    || die "the load pilot's control does not let Phase P run: $(tr '\n' ' ' < "$PRE/p_control_check.txt")"
fi
# and Phase Q only after its own: the newest results/pilot/qload_* (no other can be
# named), by bench/q_control.py --require and g1's rule for the pilot's commit
QPILOT=
if [ "$RUN" = q1 ]; then
  QPILOT=$(ls -d "$ROOT"/results/pilot/qload_* 2>/dev/null | sort | tail -1)
  [ -n "$QPILOT" ] || die "no Phase Q load pilot: run D_PILOT=load-q1 and bench/q_control.py on it first"
  q_head=$(git rev-parse HEAD 2>/dev/null) || die "not a git checkout: the control's commit cannot be compared"
  [ -z "$(git status --porcelain --untracked-files=no)" ] \
    || die "tracked files are modified: the control's commit would not describe this tree"
  python3 bench/q_control.py --require "$QPILOT" --commit "$q_head" > "$PRE/q_control_check.txt" 2>&1 \
    || die "the load pilot's control does not let Phase Q run: $(tr '\n' ' ' < "$PRE/q_control_check.txt")"
fi
# and Phase R only after its own: the newest results/pilot/rload_* (no other can be named), by
# bench/r_control.py --require, which reads the earlier ones too, and g1's rule for the pilot's commit
RPILOT=
if [ "$RUN" = r1 ]; then
  RPILOT=$(ls -d "$ROOT"/results/pilot/rload_* 2>/dev/null | sort | tail -1)
  [ -n "$RPILOT" ] || die "no Phase R load pilot: run D_PILOT=load-r1 and bench/r_control.py on it first"
  r_head=$(git rev-parse HEAD 2>/dev/null) || die "not a git checkout: the control's commit cannot be compared"
  [ -z "$(git status --porcelain --untracked-files=no)" ] \
    || die "tracked files are modified: the control's commit would not describe this tree"
  python3 bench/r_control.py --require "$RPILOT" --commit "$r_head" > "$PRE/r_control_check.txt" 2>&1 \
    || die "the load pilot's control does not let Phase R run: $(tr '\n' ' ' < "$PRE/r_control_check.txt")"
fi
# and Phase S only after its own: the newest results/pilot/sload_*, never one named for it, by
# bench/s_control.py --require, which reads the earlier ones too, and g1's rule for the pilot's commit
SPILOT=
if [ "$RUN" = "$SRUN" ]; then
  SPILOT=$(ls -d "$ROOT"/results/pilot/${SP}load_* 2>/dev/null | sort | tail -1)
  [ -n "$SPILOT" ] || die "no Phase $SL load pilot: run D_PILOT=$SPIL and bench/${SP}_control.py on it first"
  s_head=$(git rev-parse HEAD 2>/dev/null) || die "not a git checkout: the control's commit cannot be compared"
  [ -z "$(git status --porcelain --untracked-files=no)" ] \
    || die "tracked files are modified: the control's commit would not describe this tree"
  python3 bench/${SP}_control.py --require "$SPILOT" --commit "$s_head" > "$PRE/${SP}_control_check.txt" 2>&1 \
    || die "the load pilot's control does not let Phase $SL run: $(tr '\n' ' ' < "$PRE/${SP}_control_check.txt")"
fi
# and Phase M only after its own: the newest results/pilot/mload_*, or the one
# M_PILOT names (bench/m_control.py --require), by g1's rule for the pilot's commit
MPILOT=
if [ "$RUN" = m1 ]; then
  MPILOT=${M_PILOT:-$(ls -d "$ROOT"/results/pilot/mload_* 2>/dev/null | sort | tail -1)}
  [ -n "$MPILOT" ] || die "no Phase M load pilot: run D_PILOT=load-m1 and bench/m_control.py on it first"
  m_head=$(git rev-parse HEAD 2>/dev/null) || die "not a git checkout: the control's commit cannot be compared"
  [ -z "$(git status --porcelain --untracked-files=no)" ] \
    || die "tracked files are modified: the control's commit would not describe this tree"
  python3 bench/m_control.py --require "$MPILOT" --commit "$m_head" > "$PRE/m_control_check.txt" 2>&1 \
    || die "the load pilot's control does not let Phase M run: $(tr '\n' ' ' < "$PRE/m_control_check.txt")"
fi
# and Phase J only after its own: the newest results/pilot/jload_*, or the one J_PILOT names
# (bench/j_control.py --require), by g1's rule for the pilot's commit, at the addendum's J_CTX.
# Under `J_FALLBACK=106496` (a pilot and a run alike) a pilot at 114,688 of this commit, or of
# an ancestor differing in PREREGISTRATION.md alone, failed the memory margin and no other check
JPILOT=
if [ "$JZ" = 1 ] && [ -n "$JF" ]; then
  j_head=$(git rev-parse HEAD 2>/dev/null) || die "not a git checkout: the failed pilot's commit cannot be compared"
  [ -z "$(git status --porcelain --untracked-files=no)" ] \
    || die "tracked files are modified: the failed pilot's commit would not describe this tree"
  mapfile -t J_FAILED < <(ls -d "$ROOT"/results/pilot/jload_* 2>/dev/null | sort)
  python3 bench/j_control.py --fallback "$j_head" "${J_FAILED[@]}" > "$PRE/j_fallback_check.txt" 2>&1 \
    || die "\`J_FALLBACK=106496\` needs a pilot at 114,688 that failed the memory margin and no other check: $(tr '\n' ' ' < "$PRE/j_fallback_check.txt")"
fi
if [ "$RUN" = j1 ]; then
  JPILOT=${J_PILOT:-$(ls -d "$ROOT"/results/pilot/jload_* 2>/dev/null | sort | tail -1)}
  [ -n "$JPILOT" ] || die "no Phase J load pilot: run D_PILOT=load-j1 and bench/j_control.py on it first"
  j_head=$(git rev-parse HEAD 2>/dev/null) || die "not a git checkout: the control's commit cannot be compared"
  [ -z "$(git status --porcelain --untracked-files=no)" ] \
    || die "tracked files are modified: the control's commit would not describe this tree"
  python3 bench/j_control.py --require "$JPILOT" --commit "$j_head" --ctx "$J_CTX" > "$PRE/j_control_check.txt" 2>&1 \
    || die "the load pilot's control does not let Phase J run: $(tr '\n' ' ' < "$PRE/j_control_check.txt")"
fi
# and Phase K only after its own: the newest results/pilot/kload_*, or the one K_PILOT names
# (bench/k_control.py --require), by g1's rule for the pilot's commit
KPILOT=
if [ "$RUN" = k1 ]; then
  KPILOT=${K_PILOT:-$(ls -d "$ROOT"/results/pilot/kload_* 2>/dev/null | sort | tail -1)}
  [ -n "$KPILOT" ] || die "no Phase K load pilot: run D_PILOT=load-k1 and bench/k_control.py on it first"
  k_head=$(git rev-parse HEAD 2>/dev/null) || die "not a git checkout: the control's commit cannot be compared"
  [ -z "$(git status --porcelain --untracked-files=no)" ] \
    || die "tracked files are modified: the control's commit would not describe this tree"
  python3 bench/k_control.py --require "$KPILOT" --commit "$k_head" > "$PRE/k_control_check.txt" 2>&1 \
    || die "the load pilot's control does not let Phase K run: $(tr '\n' ' ' < "$PRE/k_control_check.txt")"
fi
# Phase K: the limit reads 420 W in power.limit, enforced.power.limit and NVML's enforced limit,
# NVML's range holds every registered limit, and then the very command every set and restore
# runs, `sudo -n -k nvidia-smi -i 0 -pl 420`, runs without a password (bench/k_power.py preflight;
# at 420 W it changes nothing)
if [ "$KZ" = 1 ]; then
  kpre=$(timeout "$OBS_TIMEOUT" python3 bench/k_power.py preflight 2>&1) \
    || die "the power limit cannot be set and read as Phase K needs: $(echo "$kpre" | tr '\n' ' ')"
  STATE_EXPECT=(--expect --limit "$K_REF")
fi
ic=$(python3 -c 'import json,os; print(json.load(open(os.path.expanduser("~/.claude/settings.json"))).get("idleCompaction"))' 2>/dev/null)
[ "$ic" = False ] || die "the operator's Claude Code settings do not turn idle compaction off ($ic)"
sudo -n true 2>/dev/null || die "sudo -n fails: the kernel log could not be read at the end"
# Phases P and Q class a crash from the kernel log, so it must be readable now, by the runner's command
# (bench/retest_runner.py KERNEL_LOG_CMD); the runner checks again before its first server
if [ "$ONE4" = 1 ]; then
  timeout "$OBS_TIMEOUT" sudo -n journalctl -k --no-pager -o short-iso --since "@$(date +%s)" > /dev/null 2>&1 \
    || die "the kernel log cannot be read (sudo -n journalctl -k): Phase $PH classes a crash from it"
fi
# every phase ran with the clock offsets this host applies at boot; a run in
# another state is not comparable with them (PREREGISTRATION.md, erratum).
# Phase G runs with both at 0 (its "Clock state"): once zeroed, every check is
# bench/gpu_state.sh --expect-zeroed against the maximum clocks recorded then.
# expect_state FILE WHEN: the clock check, bounded, saying which way it failed
expect_state() {
  timeout "$OBS_TIMEOUT" bash bench/gpu_state.sh "${STATE_EXPECT[@]}" > "$1" 2>&1
  local rc=$?
  [ "$rc" = 124 ] && [ "${STATE_EXPECT[0]}" != --expect ] && die "bench/gpu_state.sh ${STATE_EXPECT[*]} timed out after $OBS_TIMEOUT s ($2)"
  [ "$rc" = 124 ] && die "bench/gpu_state.sh --expect timed out after $OBS_TIMEOUT s ($2)"
  [ "$rc" = 0 ] || die "the card's clock state is not $STATE_DESC ($2): $(tr '\n' ' ' < "$1")"
}
if [ "$ZERO" = 1 ]; then
  # the query the set and the restore will use reads the offsets the boot
  # service applied: a run after a SIGKILL, offsets left at 0, refuses here
  now=$(offsets_now)
  [ "$now" = "$BOOT_CORE $BOOT_MEM" ] \
    || die "zeroing the offsets: nvidia-settings on :0 reads the offsets as '$now', not '$BOOT_CORE $BOOT_MEM'; nothing was changed"
  offsets_record "checked before the change: sudo -n env DISPLAY=:0 nvidia-settings -t -q read '$now'"
fi
expect_state "$PRE/gpu_state.txt" "before the run"
# process names only: other users' command lines stay out of the record
ps -eo pid,ppid,etimes,pcpu,comm > "$PRE/ps_start.txt" 2>&1
# every check passed: the run's directory now, and nothing in it before
mkdir -p "$(dirname "$OUT")" && mkdir "$OUT" || die "could not create $OUT"
mv "$PRE"/* "$OUT"/
PIDS=$OUT/.pids; mkdir -p "$PIDS"
# the runner records each server it starts here (bench/retest_runner.py `own_spawn`), and the energy sampler
# and the limit's restore read it and the runner's own record (bench/k_power.py, bench/k_sampler.py)
export BENCH_PIDS=$PIDS BENCH_OWNED=$PIDS/servers
ARMED=1

# g1 and load-g1: both offsets to 0, before the samplers or any server
if [ "$ZERO" = 1 ]; then
  OFFSETS_SET=1   # before the call: an interrupt during it still restores
  out=$(set_offsets 0 0) \
    || die "zeroing the offsets: nvidia-settings -a 0, 0 failed: $(echo "$out" | tr '\n' ' ')"
  now=$(offsets_now)
  offsets_record "zeroed: sudo -n env DISPLAY=:0 nvidia-settings -c :0 -a $NVS_CORE=0 -a $NVS_MEM=0, read back '$now': $(echo "$out" | tr '\n' ' ')"
  [ "$now" = "0 0" ] || die "zeroing the offsets: the offsets read back '$now' after they were set to 0, not '0 0'"
  read -r zg zm < <(timeout "$OBS_TIMEOUT" nvidia-smi --query-gpu=clocks.max.graphics,clocks.max.memory \
    --format=csv,noheader,nounits | head -1 | tr -d ',')
  [[ ${zg:-} =~ ^[0-9]{3,5}$ && ${zm:-} =~ ^[0-9]{3,5}$ ]] \
    || die "zeroing the offsets: nvidia-smi reported no maximum clocks with the offsets at 0 ('${zg:-}', '${zm:-}')"
  [ "$zg" -le 2220 ] && [ "$zm" -le 10151 ] \
    || die "zeroing the offsets: with the offsets at 0 nvidia-smi reports maximum clocks $zg, $zm, above the booted 2220, 10151"
  ZEROED=$zg,$zm
  offsets_record "maximum clocks nvidia-smi reports with the offsets at 0: graphics $zg MHz, memory $zm MHz"
  STATE_EXPECT=(--expect-zeroed "$ZEROED")
  # Phase K: every check reads the enforced limit too, at the block's limit (k_state)
  [ "$KZ" = 1 ] && STATE_EXPECT+=(--limit "$K_REF")
  STATE_DESC="the zeroed one recorded at the start (offsets 0, 0; maximum clocks $zg, $zm)"
  expect_state "$OUT/gpu_state_zeroed.txt" "after the offsets were zeroed"
  offsets_record "bench/gpu_state.sh ${STATE_EXPECT[*]} passed"
  # only now, and on the runner's env -i line: the zeroed gate and this driver's pid
  ZERO_ENV=(BENCH_CRASH_GATE="bash bench/gpu_state.sh ${STATE_EXPECT[*]}" BENCH_DRIVER_PID=$$)
fi
GATE="bash bench/gpu_state.sh ${STATE_EXPECT[*]}"

# The samplers run for the registered runs only. The load pilot keeps nothing
# a decode rate could be derived from, and a 1 s trace of utilisation and
# power over two requests is such a thing; its peak memory comes from the
# runner's own sampler.
if [ "$PILOT" = 0 ]; then
  spawn tele env BENCH_TELEMETRY_OUT="$OUT/telemetry.csv" taskset -c "$TELE_CPU" chrt -i 0 \
    bash bench/gpu_telemetry.sh raw 1 d >> "$OUT/telemetry.start" 2>&1 || die "the GPU sampler did not start"
  # every 5 s: the time, CPU and memory pressure totals, and the per-vCPU counters
  spawn host taskset -c "$TELE_CPU" chrt -i 0 bash -c 'while :; do
    printf "@ %s\n" "$(date +%s.%N)"; cat /proc/pressure/cpu /proc/pressure/memory
    grep "^cpu[0-9]" /proc/stat; sleep 5; done' > "$OUT/host.log" 2>&1 || die "the host sampler did not start"
  sleep 2
  [ -s "$OUT/telemetry.csv" ] || die "the GPU sampler wrote nothing"
  [ -s "$OUT/host.log" ] || die "the host sampler wrote nothing"
fi

# ---- Phase K: the limit, the energy sampler and the marks (bench/K_HARNESS.md, items 3 to 7)
K_CUR=${K_REF:-420}
K_CHANGED_AT=
K_ENV=()
# k_state W: every check of the card, and the runner's crash gate, at W, the enforced limit read
k_state() {
  STATE_EXPECT=(--expect-zeroed "$ZEROED" --limit "$1")
  STATE_DESC="the zeroed one recorded at the start (offsets 0, 0; maximum clocks ${ZEROED/,/, }) at $1 W, read as power.limit and as the enforced limit"
  GATE="bash bench/gpu_state.sh ${STATE_EXPECT[*]}"
  ZERO_ENV=(BENCH_CRASH_GATE="$GATE" BENCH_DRIVER_PID=$$)
}
# k_set W LABEL: W set (`sudo -n -k nvidia-smi -i 0 -pl W`, bench/k_power.py's one command string)
# only with no server of this run alive, and waited for until power.limit,
# enforced.power.limit and NVML's enforced limit all read it (bench/k_power.py, power.txt); a
# limit that never reads back stops the run. K_CHANGED_AT is CLOCK_MONOTONIC as the set began.
k_set() {
  local out rc
  [ -z "$(run_servers)" ] || die "setting $1 W ($2): a llama-server of this run is alive; the limit is set only with none"
  samplers_alive "before setting $1 W ($2)"
  out=$(timeout -k 10 300 python3 bench/k_power.py set "$1" --run "$OUT" --label "$2" --driver $$ 2>&1); rc=$?
  [ "$rc" = 0 ] || die "the power limit did not read back as $1 W in power.limit, enforced.power.limit and NVML's enforced limit ($2): $(echo "$out" | tr '\n' ' ')"
  K_CHANGED_AT=$(sed -n 's/^t_set=//p' <<< "$out")
  [[ $K_CHANGED_AT =~ ^[0-9]+(\.[0-9]+)?$ ]] || die "bench/k_power.py gave no time for the change to $1 W ($2): $(echo "$out" | tr '\n' ' ')"
  K_CUR=$1
  k_state "$1"
}
# k_floor N: the floor's window, no server alive, after waiting for P8: two marks FLOOR_S apart
k_floor() {
  local m
  [ -z "$(run_servers)" ] || die "the floor window $1: a llama-server of this run is alive"
  # the floor is the bare card's at P8: whether it was, recorded beside its marks (a floor not at P8
  # is described as such, not taken as the floor)
  if timeout -k 10 300 python3 bench/k_power.py wait-p8 --run "$OUT" --label "floor$1" > /dev/null 2>&1; then
    echo "floor$1: at P8" >> "$OUT/floor_marks.txt"
  else
    echo "floor$1: not at P8 within the wait" >> "$OUT/floor_marks.txt"
  fi
  for m in start end; do
    python3 bench/k_marks.py "$OUT/sampler" "floor$1__$m" >> "$OUT/floor_marks.txt" 2>&1 \
      || echo "floor$1__$m: not confirmed" >> "$OUT/floor_marks.txt"
    [ "$m" = start ] && sleep "$K_FLOOR_S"
  done
}
# k_watch: while the runner runs, the energy sampler alive and its 1 s record growing; no line for
# STALL_S seconds, or the sampler gone, stops the run
k_watch() {
  local last= now since
  since=${EPOCHREALTIME/./}
  while alive runner; do
    alive ksampler || die "the energy sampler is gone"
    now=$(tail -n 1 "$OUT/sampler/state.csv" 2>/dev/null)
    if [ "$now" != "$last" ]; then
      last=$now since=${EPOCHREALTIME/./}
    elif (( ${EPOCHREALTIME/./} - since > K_STALL_S * 1000000 )); then
      die "the energy sampler wrote no line of its 1 s record for $K_STALL_S s"
    fi
    sleep 1
  done
}
if [ "$KZ" = 1 ]; then
  k_state "$K_REF"
  # on vCPU 11 beside the 1 s and 5 s samplers, at normal priority: field 186 is read every 0.1 s
  spawn ksampler taskset -c "$TELE_CPU" python3 bench/k_sampler.py --run "$OUT" --driver $$ \
    >> "$OUT/sampler.console" 2>&1 || die "the energy sampler did not start"
  for i in $(seq 1 100); do [ "$(wc -l 2>/dev/null < "$OUT/sampler/state.csv" || echo 0)" -ge 2 ] && break; sleep 0.1; done
  [ "$(wc -l 2>/dev/null < "$OUT/sampler/state.csv" || echo 0)" -ge 2 ] \
    || die "the energy sampler wrote no line of its 1 s record: $(tr '\n' ' ' < "$OUT/sampler.console")"
  K_ENV=(BENCH_K_SAMPLER="$OUT/sampler" BENCH_K_RUN="$OUT")
fi

{
  echo "date: $(date -Iseconds)"; echo "host: $(hostname)"; uname -a
  if [ "$QZ" = 1 ]; then
    echo "llama-server (the stock build, which no arm of Phase $PH runs): $ver" | tr '\n' ' '; echo
  else
    echo "llama-server: $ver" | tr '\n' ' '; echo
  fi
  if [ "$QZ" = 1 ]; then
    echo "llama-server (Phase N's build, $H_ALT): $hver" | tr '\n' ' '; echo
    echo "build's clone: $H_CLONE  HEAD $hhead  tree $htree  status: clean"
    echo "build's record: $N_RECORD sha256 $HREC_SHA; $(tail -1 "$OUT/n_builds_check.txt")"
    echo "Phase N plan: $(tr '\n' ' ' <<< "$NPLAN")"
    if [ "$PZ" = 1 ]; then
      echo "Phase P plan: $(tr '\n' ' ' <<< "$PPLAN")"
      echo "Phase P pilot's further prompts: $P_PILOT_LONG"
      echo "kernel log: read by sudo -n journalctl -k before the run"
    elif [ "$QQ" = 1 ]; then
      echo "Phase Q plan: $(tr '\n' ' ' <<< "$QPLAN")"
      echo "Phase Q design: $Q_DESIGN"
      echo "Phase Q pilot's prompts: $Q_PILOT_PROMPTS, each arm $Q_REPEATS times"
      echo "kernel log: read by sudo -n journalctl -k before the run"
    elif [ "$RZ" = 1 ]; then
      echo "Phase R plan: $(tr '\n' ' ' <<< "$RPLAN")"
      # the further prompts are the pilot's alone: bench/r_control.py holds the pilot's env.txt to them
      [ "$PILOT" = load-r1 ] && echo "Phase R pilot's further prompts: $R_PILOT_LONG"
      echo "kernel log: read by sudo -n journalctl -k before the run"
      echo "old model file: $R_OLD_REL sha256 $R_OLD_SHA ($R_OLD_BYTES bytes)"
    elif [ "$SZ" = 1 ]; then
      echo "Phase $SL plan: $(tr '\n' ' ' <<< "$SPLAN")"
      # the further prompts are the pilot's alone: bench/${SP}_control.py holds the pilot's env.txt to them
      [ "$PILOT" = "$SPIL" ] && echo "Phase $SL pilot's further prompts: $S_PILOT_LONG"
      echo "kernel log: read by sudo -n journalctl -k before the run"
    else
      echo "Qwen3.6's file: $N_Q36_REL sha256 $N_Q36_SHA ($N_Q36_BYTES bytes)"
    fi
  elif [ "$HZ" = 1 ]; then
    echo "llama-server (#33778, $H_ALT): $hver" | tr '\n' ' '; echo
    echo "#33778 clone: $H_CLONE  HEAD $hhead  tree $htree  status: clean"
    echo "builds' record: docs/builds/a274a3948-pr33778.PROVENANCE.txt sha256 $HREC_SHA; $(tail -1 "$OUT/h_builds_check.txt")"
  fi
  echo "run: ${RUN:-none}  seed: ${SEED:-none}  arms: ${ARMS:-none}"
  echo "pilot: $PILOT  client cpus: $CLIENT_CPUS  sampler cpu: $TELE_CPU"
  env | grep -E '^(BENCH_|LLAMA_SERVER_BIN|MODEL_)' | sort
  cat "$M.sha256ok" "$M2.sha256ok"
  if [ "$RUN" = d1 ] || [ "$PILOT" = load ]; then cat "$DRAFT.sha256ok"; echo "drafter bytes: $DRAFT_BYTES"; fi
  [ "$RUN" = e1 ] && echo "positive control: $(head -1 "$OUT/e_control_check.txt")"
  [ "$RUN" = f1 ] && echo "positive control: $(head -1 "$OUT/f_control_check.txt")"
  [ "$RUN" = g1 ] && echo "positive control: $(head -1 "$OUT/g_control_check.txt")"
  [ "$RUN" = h1 ] && echo "positive control: $(head -1 "$OUT/h_control_check.txt")"
  [ "$RUN" = i1 ] && echo "positive control: $(head -1 "$OUT/i_control_check.txt")"
  [ "$RUN" = m1 ] && echo "positive control: $(head -1 "$OUT/m_control_check.txt")"
  [ "$RUN" = j1 ] && echo "positive control: $(head -1 "$OUT/j_control_check.txt")"
  [ "$JZ" = 1 ] && [ -n "$JF" ] && echo "fallback: $(head -1 "$OUT/j_fallback_check.txt")"
  if [ "$NZ" = 1 ]; then
    echo "new model file: $M_NEW_REL sha256 $M_NEW_SHA ($M_NEW_BYTES bytes)"
    { [ "$KZ" = 1 ] || [ "$QZ" = 1 ]; } && echo "its second file: ${M_NEW2#"$ROOT"/} sha256 $K_SECOND_SHA ($K_SECOND_BYTES bytes)"
    sed 's/^/model check: /' "$OUT/m_models_check.txt"
  fi
  [ "$RUN" = k1 ] && echo "positive control: $(head -1 "$OUT/k_control_check.txt")"
  [ "$RUN" = n1 ] && echo "positive control: $(head -1 "$OUT/n_control_check.txt")"
  [ "$RUN" = p1 ] && echo "positive control: $(head -1 "$OUT/p_control_check.txt")"
  [ "$RUN" = q1 ] && echo "positive control: $(head -1 "$OUT/q_control_check.txt")"
  [ "$RUN" = r1 ] && echo "positive control: $(head -1 "$OUT/r_control_check.txt")"
  [ "$RUN" = "$SRUN" ] && echo "positive control: $(head -1 "$OUT/${SP}_control_check.txt")"
  if [ "$KZ" = 1 ]; then
    echo "Phase K plan: $(tr '\n' ' ' <<< "$KPLAN")"
    echo "Phase K power preflight: 420 W in power.limit, enforced.power.limit and NVML; sudo -n -k nvidia-smi -i 0 -pl 420 passed"
    echo "energy sampler: bench/k_sampler.py on vCPU $TELE_CPU, pid $(cat "$PIDS/ksampler")"
  fi
  if [ "$ZERO" = 1 ]; then
    echo "offsets_zeroed: yes (graphics 0, memory transfer rate 0; maximum clocks then ${ZEROED/,/, } MHz)"
    if [ "$JZ" = 1 ]; then
      echo "J_CTX: $J_CTX  request limits: $J_LIMITS  prompts' manifest sha256: $JMAN_SHA"
    elif [ "$HZ" = 1 ]; then
      echo "request limit: all:$H_LIMIT  prompt file sha256: $HPROMPT_SHA"
    else
      echo "G_CTX: $G_CTX  request limits: $G_LIMITS  prompts' manifest sha256: $GMAN_SHA"
    fi
  else
    echo "offsets_zeroed: no (as booted: graphics +$BOOT_CORE, memory transfer rate +$BOOT_MEM)"
  fi
  echo "crash gate and every check of the card in the run: $GATE"
  cat "$OUT/gpu_state.txt"
  [ "$ZERO" = 1 ] && { echo "after zeroing:"; cat "$OUT/gpu_state_zeroed.txt"; }
  nvidia-smi --query-gpu=name,driver_version,power.limit --format=csv
  free -b; df -h /tmp | tail -1
  echo "loadavg: $(cat /proc/loadavg)"
  echo "idleCompaction in the operator's Claude Code settings: $ic"
  echo "graphics and compute processes on the card:"; nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader
  nvidia-smi | sed -n '/Processes/,$p'
  echo "git: $(git rev-parse HEAD) $(git status --porcelain --untracked-files=no | wc -l) modified tracked files"
} > "$OUT/env.txt" 2>&1

# samplers: a run whose 1 s or 5 s sampler died has no record of its conditions
samplers_alive() {
  if [ "$KZ" = 1 ]; then alive ksampler || die "the energy sampler died ($1)"; fi
  [ "$PILOT" != 0 ] && return 0
  alive tele || die "the GPU sampler died ($1)"
  alive host || die "the host sampler died ($1)"
}

# run_square DIR [ENV=VALUE ...]: one runner invocation into $OUT/DIR
run_square() {
  local dir=$1; shift
  echo "[$(date +%T)] $dir: $*"
  spawn runner env -i "${RUNNER_ENV[@]}" BENCH_PIDS="$PIDS" BENCH_OWNED="$PIDS/servers" BENCH_OUT="$OUT/$dir" "$@" \
    "${ZERO_ENV[@]}" taskset -c "$CLIENT_CPUS" python3 bench/retest_runner.py > "$OUT/$dir.console" 2>&1 \
    || die "the runner did not start"
  # Phase K: the energy sampler watched while the runner runs
  [ "${KZ:-0}" = 1 ] && k_watch
  wait "${WAITPID[runner]}"; local rc=$?
  unset "WAITPID[runner]"; rm -f "$PIDS/runner"
  echo "[$(date +%T)] $dir exited $rc"
  # the runner stops at the first crash after which the card's state check
  # fails: it writes CRASH_GATE_FAILED and exits 3, and either ends the run
  [ -f "$OUT/$dir/CRASH_GATE_FAILED" ] \
    && die "$dir: bench/gpu_state.sh ${STATE_EXPECT[*]} failed after a crash: $(cat "$OUT/$dir/CRASH_GATE_FAILED")"
  # Phase G: a hang stops the run, and so does a load pilot stopped by load
  # failures; neither writes an end marker, so these come first
  if [ "$rc" = 4 ] || [ -f "$OUT/$dir/HANG.json" ]; then
    die "hang: $dir: a request unanswered within its limit while its server was alive (exit $rc): $(tr '\n' ' ' < "$OUT/$dir/HANG.json" 2>/dev/null)"
  fi
  if [ "$rc" = 5 ] || [ -f "$OUT/$dir/LOAD_STOPPED.json" ]; then
    die "load failure: $dir: four attempts of a request crashed, a load failure among them (exit $rc): $(tr '\n' ' ' < "$OUT/$dir/LOAD_STOPPED.json" 2>/dev/null)"
  fi
  # Phase N: a measured request about to reach a server that had completed no warm-up
  # (exit 6 is also the runner's when it finds its driver gone: the file decides)
  if [ -f "$OUT/$dir/NO_WARMUP.json" ]; then
    die "no warm-up: $dir: a measured request was about to reach a server that had completed no warm-up (exit $rc): $(tr '\n' ' ' < "$OUT/$dir/NO_WARMUP.json" 2>/dev/null)"
  fi
  [ -f "$OUT/$dir/LIMIT_CHANGED.json" ] \
    && die "$dir: the runner read the limit other than its block's: $(tr '\n' ' ' < "$OUT/$dir/LIMIT_CHANGED.json")"
  [ "$rc" = 3 ] && die "$dir: the runner stopped the run (exit 3)"
  # A crashed arm-run makes the runner write RUN_FAILED.json; the analysis counts
  # what is valid and lists the rest. Neither marker means it did not finish.
  if [ -f "$OUT/$dir/RUN_COMPLETE.json" ]; then :
  elif [ -f "$OUT/$dir/RUN_FAILED.json" ]; then echo "$dir: RUN_FAILED.json"
  else die "$dir wrote neither RUN_COMPLETE.json nor RUN_FAILED.json (exit $rc)"
  fi
  samplers_alive "after $dir"
}

# retry_round N PREFIX: the arm-runs analysis/d_report.py says need attempt N+1
# (N = 1: every cell not counted after the square; N = 2: baselines still not
# counted after their first retry), each in a run of its own. The list is read
# on its own descriptor, so nothing a runner does with its input can consume it.
retry_round() {
  local n=$1 prefix=$2 arm rep
  # a reason that voids half the square, the baselines among it, stops the run
  # here; die writes it to STOPPED.txt in the run's directory
  python3 analysis/d_report.py --retries "$n" "$OUT" > "$OUT/retries_$n.txt" 2> "$OUT/retries_$n.err" \
    || die "no retries chosen ($n): $(cat "$OUT/retries_$n.err" "$OUT/retries_$n.txt" | tr '\n' ' ')"
  while read -r -u 3 arm rep; do
    run_square "${prefix}_${arm}_rep${rep}" BENCH_ARMS="$arm" BENCH_REPEATS=1 BENCH_ORDER=cyclic
  done 3< "$OUT/retries_$n.txt"
}

# g_retry_round N PREFIX: Phase G's retries are by request: one runner
# invocation per (arm, block, tags) line of analysis/g_report.py --retries N,
# holding only that arm-run's missing requests in their registered order
g_retry_round() {
  local n=$1 prefix=$2 arm rep tags
  python3 analysis/g_report.py --retries "$n" "$OUT" > "$OUT/retries_$n.txt" 2> "$OUT/retries_$n.err" \
    || die "no retries chosen by request ($n): $(tr '\n' ' ' < "$OUT/retries_$n.err"; tr '\n' ' ' < "$OUT/retries_$n.txt")"
  while read -r -u 3 arm rep tags; do
    [[ ,$ARMS, == *",$arm,"* && $rep =~ ^[0-9]+$ && $tags =~ ^g_[a-z0-9_]+(,g_[a-z0-9_]+)*$ ]] \
      || die "retries_$n.txt holds a line that is not ARM BLOCK TAGS of this run: '$arm $rep $tags'"
    run_square "${prefix}_${arm}_rep${rep}" BENCH_ARMS="$arm" BENCH_ORDER=cyclic BENCH_REPEATS=1 \
      BENCH_ONLY_TAGS="$tags" BENCH_BLOCK="$rep"
  done 3< "$OUT/retries_$n.txt"
}

# h_retry_round N PREFIX: Phase H's, by request as g1's: one runner invocation per
# (arm, block, tags) line of analysis/h_report.py --retries N, the tags h100's
h_retry_round() {
  local n=$1 prefix=$2 arm rep tags
  python3 analysis/h_report.py --retries "$n" "$OUT" > "$OUT/retries_$n.txt" 2> "$OUT/retries_$n.err" \
    || die "no retries chosen by request ($n): $(tr '\n' ' ' < "$OUT/retries_$n.err"; tr '\n' ' ' < "$OUT/retries_$n.txt")"
  while read -r -u 3 arm rep tags; do
    [[ ,$ARMS, == *",$arm,"* && $rep =~ ^[0-9]+$
       && $tags =~ ^(dolly|gsm|he)[0-9]+_[a-z_]+(,(dolly|gsm|he)[0-9]+_[a-z_]+)*$ ]] \
      || die "retries_$n.txt holds a line that is not ARM BLOCK TAGS of this h1 run: '$arm $rep $tags'"
    run_square "${prefix}_${arm}_rep${rep}" BENCH_ARMS="$arm" BENCH_ORDER=cyclic BENCH_REPEATS=1 \
      BENCH_BLOCK="$rep" BENCH_ONLY_TAGS="$tags"
  done 3< "$OUT/retries_$n.txt"
}

# i_retry_round N PREFIX: Phase I's, by request as h1's, from analysis/i_report.py
i_retry_round() {
  local n=$1 prefix=$2 arm rep tags
  python3 analysis/i_report.py --retries "$n" "$OUT" > "$OUT/retries_$n.txt" 2> "$OUT/retries_$n.err" \
    || die "no retries chosen by request ($n): $(tr '\n' ' ' < "$OUT/retries_$n.err"; tr '\n' ' ' < "$OUT/retries_$n.txt")"
  while read -r -u 3 arm rep tags; do
    [[ ,$ARMS, == *",$arm,"* && $rep =~ ^[0-9]+$
       && $tags =~ ^(dolly|gsm|he)[0-9]+_[a-z_]+(,(dolly|gsm|he)[0-9]+_[a-z_]+)*$ ]] \
      || die "retries_$n.txt holds a line that is not ARM BLOCK TAGS of this i1 run: '$arm $rep $tags'"
    run_square "${prefix}_${arm}_rep${rep}" BENCH_ARMS="$arm" BENCH_ORDER=cyclic BENCH_REPEATS=1 BENCH_BLOCK="$rep" BENCH_ONLY_TAGS="$tags"
  done 3< "$OUT/retries_$n.txt"
}

# n_retry_round N PREFIX: Phase N's, by request as i1's, from analysis/n_report.py
n_retry_round() {
  local n=$1 prefix=$2 arm rep tags
  python3 analysis/n_report.py --retries "$n" "$OUT" > "$OUT/retries_$n.txt" 2> "$OUT/retries_$n.err" \
    || die "no retries chosen by request ($n): $(tr '\n' ' ' < "$OUT/retries_$n.err"; tr '\n' ' ' < "$OUT/retries_$n.txt")"
  while read -r -u 3 arm rep tags; do
    [[ ,$ARMS, == *",$arm,"* && $rep =~ ^[0-9]+$
       && $tags =~ ^(dolly|gsm|he)[0-9]+_[a-z_]+(,(dolly|gsm|he)[0-9]+_[a-z_]+)*$ ]] \
      || die "retries_$n.txt holds a line that is not ARM BLOCK TAGS of this n1 run: '$arm $rep $tags'"
    run_square "${prefix}_${arm}_rep${rep}" BENCH_ARMS="$arm" BENCH_ORDER=cyclic BENCH_REPEATS=1 BENCH_BLOCK="$rep" BENCH_ONLY_TAGS="$tags"
  done 3< "$OUT/retries_$n.txt"
}

# p_retry_round N PREFIX: Phase P's, by whole arm-run as D3's (no request is resumed with an arm at two
# or four in flight in the run): one runner invocation per (arm, block) line of analysis/p_report.py
# --retries N, the arm-run's every prompt in its block
p_retry_round() {
  local n=$1 prefix=$2 arm rep rest
  python3 analysis/p_report.py --retries "$n" "$OUT" > "$OUT/retries_$n.txt" 2> "$OUT/retries_$n.err" \
    || die "no retries chosen ($n): $(tr '\n' ' ' < "$OUT/retries_$n.err"; tr '\n' ' ' < "$OUT/retries_$n.txt")"
  while read -r -u 3 arm rep rest; do
    [[ ,$ARMS, == *",$arm,"* && $rep =~ ^[0-9]+$ && -z $rest ]] \
      || die "retries_$n.txt holds a line that is not ARM BLOCK of this p1 run: '$arm $rep${rest:+ $rest}'"
    run_square "${prefix}_${arm}_rep${rep}" BENCH_ARMS="$arm" BENCH_ORDER=cyclic BENCH_REPEATS=1 BENCH_BLOCK="$rep"
  done 3< "$OUT/retries_$n.txt"
}

# q_retry_round N PREFIX: Phase Q's, by request as n1's, from analysis/q_report.py, each invocation told its
# round (BENCH_Q_ROUND), whose requests do not enter KN1
q_retry_round() {
  local n=$1 prefix=$2 arm rep tags
  python3 analysis/q_report.py --retries "$n" "$OUT" > "$OUT/retries_$n.txt" 2> "$OUT/retries_$n.err" \
    || die "no retries chosen by request ($n): $(tr '\n' ' ' < "$OUT/retries_$n.err"; tr '\n' ' ' < "$OUT/retries_$n.txt")"
  while read -r -u 3 arm rep tags; do
    [[ ,$ARMS, == *",$arm,"* && $rep =~ ^[0-9]+$
       && $tags =~ ^(dolly|gsm|he)[0-9]+_[a-z_]+(,(dolly|gsm|he)[0-9]+_[a-z_]+)*$ ]] \
      || die "retries_$n.txt holds a line that is not ARM BLOCK TAGS of this q1 run: '$arm $rep $tags'"
    run_square "${prefix}_${arm}_rep${rep}" BENCH_ARMS="$arm" BENCH_ORDER=cyclic BENCH_REPEATS=1 BENCH_BLOCK="$rep" \
      BENCH_ONLY_TAGS="$tags" BENCH_Q_ROUND="$n"
  done 3< "$OUT/retries_$n.txt"
}

# r_retry_round N PREFIX: Phase R's, by whole arm-run as Phase P's, one runner invocation per `ARM
# SUBBLOCK` line of analysis/r_report.py --retries N, the arm-run's every prompt. Exit 0 may name none;
# any other exit, and the reason it gives (one reason keeping half or more of the square from counting,
# or a square's manifest that cannot be read), stops the run
r_retry_round() {
  local n=$1 prefix=$2 arm sub more
  python3 analysis/r_report.py --retries "$n" "$OUT" > "$OUT/retries_$n.txt" 2> "$OUT/retries_$n.err" \
    || die "no retries chosen for Phase R ($n): $(tr '\n' ' ' < "$OUT/retries_$n.err"; tr '\n' ' ' < "$OUT/retries_$n.txt")"
  while read -r -u 3 arm sub more; do
    # one arm of the run's twelve, one of its eight sub-blocks, and nothing after
    [[ $arm != *,* && ,$ARMS, == *",$arm,"* && $sub =~ ^[0-7]$ && -z $more ]] \
      || die "retries_$n.txt holds a line that is not ARM SUBBLOCK of this r1 run: '$arm $sub${more:+ $more}'"
    run_square "${prefix}_${arm}_rep${sub}" BENCH_ARMS="$arm" BENCH_ORDER=cyclic BENCH_REPEATS=1 BENCH_BLOCK="$sub"
  done 3< "$OUT/retries_$n.txt"
}

# s_retry_round N PREFIX: Phase S's, by whole arm-run as Phase R's, one runner invocation per `ARM
# SUBBLOCK` line of analysis/s_report.py --retries N (Phase V's of analysis/v_report.py), the arm-run's every prompt
s_retry_round() {
  local n=$1 prefix=$2 arm sub more last
  python3 analysis/${SP}_report.py --retries "$n" "$OUT" > "$OUT/retries_$n.txt" 2> "$OUT/retries_$n.err" \
    || die "no retries chosen for Phase $SL ($n): $(tr '\n' ' ' < "$OUT/retries_$n.err"; tr '\n' ' ' < "$OUT/retries_$n.txt")"
  while read -r -u 3 arm sub more; do
    # one arm of the run's, one of its condition's sub-blocks (0 to 3 at one request in flight and for Phase V's
    # control, 0 to 7 at two and four), and nothing after
    last=3
    [[ $arm == *-c[24] && $arm != *-aa[12]-* ]] && last=7
    [[ ,$ARMS, == *",$arm,"* && $arm != *,* && $sub =~ ^[0-9]$ && -z $more ]] && [ "$sub" -le "$last" ] \
      || die "retries_$n.txt holds a line that is not ARM SUBBLOCK of this $SRUN run: '$arm $sub${more:+ $more}'"
    run_square "${prefix}_${arm}_rep${sub}" BENCH_ARMS="$arm" BENCH_ORDER=cyclic BENCH_BLOCK="$sub" BENCH_REPEATS=1
  done 3< "$OUT/retries_$n.txt"
}

# m_retry_round N PREFIX: Phase M's, by request as h1's, from analysis/m_report.py
m_retry_round() {
  local n=$1 prefix=$2 arm rep tags
  python3 analysis/m_report.py --retries "$n" "$OUT" > "$OUT/retries_$n.txt" 2> "$OUT/retries_$n.err" \
    || die "no retries chosen by request ($n): $(tr '\n' ' ' < "$OUT/retries_$n.err"; tr '\n' ' ' < "$OUT/retries_$n.txt")"
  while read -r -u 3 arm rep tags; do
    [[ ,$ARMS, == *",$arm,"* && $rep =~ ^[0-9]+$
       && $tags =~ ^(dolly|gsm|he)[0-9]+_[a-z_]+(,(dolly|gsm|he)[0-9]+_[a-z_]+)*$ ]] \
      || die "retries_$n.txt holds a line that is not ARM BLOCK TAGS of this m1 run: '$arm $rep $tags'"
    run_square "${prefix}_${arm}_rep${rep}" BENCH_ARMS="$arm" BENCH_ORDER=cyclic BENCH_REPEATS=1 BENCH_BLOCK="$rep" BENCH_ONLY_TAGS="$tags"
  done 3< "$OUT/retries_$n.txt"
}

# j_retry_round N PREFIX: Phase J's, by request as g1's, from analysis/j_report.py, the tags
# Phase G's at 65,536 and the top level
j_retry_round() {
  local n=$1 prefix=$2 arm rep tags
  python3 analysis/j_report.py --retries "$n" "$OUT" > "$OUT/retries_$n.txt" 2> "$OUT/retries_$n.err" \
    || die "no retries chosen by request ($n): $(tr '\n' ' ' < "$OUT/retries_$n.err"; tr '\n' ' ' < "$OUT/retries_$n.txt")"
  while read -r -u 3 arm rep tags; do
    [[ ,$ARMS, == *",$arm,"* && $rep =~ ^[0-9]+$
       && $tags =~ ^g_[bc][1-4]_(65536|$J_TOP)(,g_[bc][1-4]_(65536|$J_TOP))*$ ]] \
      || die "retries_$n.txt holds a line that is not ARM BLOCK TAGS of this j1 run: '$arm $rep $tags'"
    run_square "${prefix}_${arm}_rep${rep}" BENCH_ARMS="$arm" BENCH_ORDER=cyclic BENCH_REPEATS=1 BENCH_BLOCK="$rep" BENCH_ONLY_TAGS="$tags"
  done 3< "$OUT/retries_$n.txt"
}

# k_retry_round N PREFIX: Phase K's, by request as h1's, from analysis/k_report.py, each at its
# block's limit: set and waited for, the card checked and, after a change, settled, before its
# runner invocation starts
k_retry_round() {
  local n=$1 prefix=$2 arm rep tags lim settle
  python3 analysis/k_report.py --retries "$n" "$OUT" > "$OUT/retries_$n.txt" 2> "$OUT/retries_$n.err" \
    || die "no retries chosen by request ($n): $(tr '\n' ' ' < "$OUT/retries_$n.err"; tr '\n' ' ' < "$OUT/retries_$n.txt")"
  while read -r -u 3 arm rep tags; do
    [[ ,$ARMS, == *",$arm,"* && $rep =~ ^[0-9]+$
       && $tags =~ ^(dolly|gsm|he)[0-9]+_[a-z_]+(,(dolly|gsm|he)[0-9]+_[a-z_]+)*$ ]] \
      || die "retries_$n.txt holds a line that is not ARM BLOCK TAGS of this k1 run: '$arm $rep $tags'"
    lim=$(awk -v b="$rep" '$1 == b {print $3}' <<< "$KBLOCKS")
    [ -n "$lim" ] || die "retries_$n.txt names block $rep, which this k1 run does not have"
    settle=()
    if [ "$lim" != "$K_CUR" ]; then
      k_set "$lim" "${prefix}_${arm}_rep${rep}"
      settle=(BENCH_K_SETTLE_FROM="$K_CHANGED_AT" BENCH_K_SETTLE="$K_SETTLE")
    fi
    expect_state "$OUT/gpu_state_${prefix}_${arm}_rep${rep}.txt" "before ${prefix}_${arm}_rep${rep} at $lim W"
    run_square "${prefix}_${arm}_rep${rep}" BENCH_ARMS="$arm" BENCH_ORDER=cyclic BENCH_REPEATS=1 BENCH_BLOCK="$rep" \
      BENCH_ONLY_TAGS="$tags" BENCH_K_LIMIT="$lim" "${settle[@]}" "${K_ENV[@]}"
  done 3< "$OUT/retries_$n.txt"
}

# k_run: Phase K's run (D_RUN=k1)
k_run() {
  local b p lim order settle
  k_floor 1
  # the warm-up arm-run at 420 W over the 100 prompts, not analysed
  run_square warmup BENCH_ARMS="$K_BASE" BENCH_REPEATS=1 BENCH_ORDER=cyclic BENCH_BLOCK=0 BENCH_K_LIMIT="$K_CUR" \
    "${K_ENV[@]}"
  while read -r -u 3 b p lim order; do
    settle=()
    if [ "$lim" != "$K_CUR" ]; then
      k_set "$lim" "block$b"
      settle=(BENCH_K_SETTLE_FROM="$K_CHANGED_AT" BENCH_K_SETTLE="$K_SETTLE")
    fi
    # stock clocks and the block's limit, both readings, at every block, with no server alive
    expect_state "$OUT/gpu_state_block$b.txt" "block $b (pass $p) at $lim W, before its runner"
    run_square "$(printf 'b%02d' "$b")" BENCH_ARMS="$order" BENCH_REPEATS=1 BENCH_ORDER=cyclic BENCH_BLOCK="$b" \
      BENCH_K_LIMIT="$lim" "${settle[@]}" "${K_ENV[@]}"
  done 3<<< "$KBLOCKS"
  k_floor 2
  k_retry_round 1 retry
  k_retry_round 2 retry2
  retries_ran
  [ "$K_CUR" = "$K_REF" ] || k_set "$K_REF" end
}

# k_pilot: Phase K's load pilot (D_PILOT=load-k1): at each limit in descending order the four arms
# once each, the first two prompts, with the marks and no settling; 420 W at the end
k_pilot() {
  local lim
  for lim in "${K_LIMITS[@]}"; do
    [ "$lim" = "$K_CUR" ] || k_set "$lim" "pilot_$lim"
    expect_state "$OUT/gpu_state_pilot_$lim.txt" "the load pilot at $lim W, before its runner"
    run_square "k1_$lim" BENCH_ARMS="$LOAD_K1" BENCH_REPEATS=1 BENCH_ORDER=cyclic BENCH_LOAD_PILOT=on \
      BENCH_K_LIMIT="$lim" "${K_ENV[@]}"
  done
  [ "$K_CUR" = "$K_REF" ] || k_set "$K_REF" pilot_end
}

# every retry the lists named ran, into its own directory, and finished
retries_ran() {
  local n prefix arm rep d
  for n in 1 2; do
    prefix=retry; [ "$n" = 2 ] && prefix=retry2
    [ -f "$OUT/retries_$n.txt" ] || die "retries_$n.txt is missing"
    while read -r -u 4 arm rep _; do
      d="$OUT/${prefix}_${arm}_rep${rep}"
      [ -d "$d" ] || die "the retry of $arm rep$rep in retries_$n.txt has no directory"
      [ -f "$d/RUN_COMPLETE.json" ] || [ -f "$d/RUN_FAILED.json" ] \
        || die "the retry of $arm rep$rep wrote neither marker"
    done 4< "$OUT/retries_$n.txt"
  done
}

if [ "$RUN" = g1 ]; then
  # Phase G: the square, then two retry rounds by request, in this invocation,
  # so in the same zeroed state
  run_square sq1 BENCH_ARMS="$ARMS" BENCH_REPEATS="$REPEATS" BENCH_ORDER=williams BENCH_SCHEDULE_SEED="$SEED"
  g_retry_round 1 retry
  g_retry_round 2 retry2
  retries_ran
elif [ "$RUN" = h1 ]; then
  # Phase H: the same, its retries by request from analysis/h_report.py
  run_square sq1 BENCH_ARMS="$ARMS" BENCH_REPEATS="$REPEATS" BENCH_ORDER=williams BENCH_SCHEDULE_SEED="$SEED"
  h_retry_round 1 retry
  h_retry_round 2 retry2
  retries_ran
elif [ "$RUN" = i1 ]; then
  # Phase I: the same, its retries by request from analysis/i_report.py
  run_square sq1 BENCH_ARMS="$ARMS" BENCH_REPEATS="$REPEATS" BENCH_ORDER=williams BENCH_SCHEDULE_SEED="$SEED"
  i_retry_round 1 retry
  i_retry_round 2 retry2
  retries_ran
elif [ "$RUN" = n1 ]; then
  # Phase N: the same, its retries by request from analysis/n_report.py
  run_square sq1 BENCH_ARMS="$ARMS" BENCH_REPEATS="$REPEATS" BENCH_ORDER=williams BENCH_SCHEDULE_SEED="$SEED"
  n_retry_round 1 retry
  n_retry_round 2 retry2
  retries_ran
elif [ "$RUN" = p1 ]; then
  # Phase P: the square, then two retry rounds by whole arm-run from analysis/p_report.py
  run_square sq1 BENCH_ARMS="$ARMS" BENCH_REPEATS="$REPEATS" BENCH_ORDER=williams BENCH_SCHEDULE_SEED="$SEED"
  p_retry_round 1 retry
  p_retry_round 2 retry2
  retries_ran
elif [ "$RUN" = q1 ]; then
  # Phase Q: the registered design's square, round 0, then two retry rounds by request from
  # analysis/q_report.py
  run_square sq1 BENCH_ARMS="$ARMS" BENCH_REPEATS="$REPEATS" BENCH_ORDER=williams BENCH_SCHEDULE_SEED="$SEED" \
    BENCH_Q_ROUND=0
  q_retry_round 1 retry
  q_retry_round 2 retry2
  retries_ran
elif [ "$RUN" = r1 ]; then
  # Phase R: the square, then two retry rounds by whole arm-run from analysis/r_report.py
  run_square sq1 BENCH_ARMS="$ARMS" BENCH_REPEATS="$REPEATS" BENCH_ORDER=williams BENCH_SCHEDULE_SEED="$SEED"
  r_retry_round 1 retry
  r_retry_round 2 retry2
  retries_ran
elif [ "$RUN" = "$SRUN" ]; then
  # Phase S: the squares, then two retry rounds by whole arm-run from analysis/s_report.py; Phase V the same
  # from analysis/v_report.py
  run_square sq1 BENCH_ARMS="$ARMS" BENCH_REPEATS="$REPEATS" BENCH_ORDER=williams BENCH_SCHEDULE_SEED="$SEED"
  s_retry_round 1 retry
  s_retry_round 2 retry2
  retries_ran
elif [ "$RUN" = j1 ]; then
  # Phase J: the same, its retries by request from analysis/j_report.py
  run_square sq1 BENCH_ARMS="$ARMS" BENCH_REPEATS="$REPEATS" BENCH_ORDER=williams BENCH_SCHEDULE_SEED="$SEED"
  j_retry_round 1 retry
  j_retry_round 2 retry2
  retries_ran
elif [ "$RUN" = k1 ]; then
  # Phase K: the floor, the warm-up, the blocks one invocation each at their limit, the floor
  # again, and two retry rounds by request at each request's limit
  k_run
elif [ "$RUN" = m1 ]; then
  # Phase M: the same, its retries by request from analysis/m_report.py
  run_square sq1 BENCH_ARMS="$ARMS" BENCH_REPEATS="$REPEATS" BENCH_ORDER=williams BENCH_SCHEDULE_SEED="$SEED"
  m_retry_round 1 retry
  m_retry_round 2 retry2
  retries_ran
else
case $PILOT in
  load)
    run_square on BENCH_ARMS="$LOAD_ON" BENCH_REPEATS=1 BENCH_ORDER=cyclic BENCH_LOAD_PILOT=on \
      MODEL_DRAFT="$DRAFT"
    run_square off BENCH_ARMS="$LOAD_OFF" BENCH_REPEATS=1 BENCH_ORDER=cyclic BENCH_LOAD_PILOT=on \
      BENCH_THINK=off BENCH_HARDCAP_SUFFIX=-cap ;;
  load-e1)
    run_square e1 BENCH_ARMS="$LOAD_E1" BENCH_REPEATS=1 BENCH_ORDER=cyclic BENCH_LOAD_PILOT=on ;;
  load-g1)
    run_square g1 BENCH_ARMS="$LOAD_G1" BENCH_REPEATS=1 BENCH_ORDER=cyclic BENCH_LOAD_PILOT=on BENCH_PILOT_SET=g1 ;;
  load-h1)
    run_square h1 BENCH_ARMS="$LOAD_H1" BENCH_REPEATS=1 BENCH_ORDER=cyclic BENCH_LOAD_PILOT=on ;;
  load-i1)
    run_square i1 BENCH_ARMS="$LOAD_I1" BENCH_REPEATS=1 BENCH_ORDER=cyclic BENCH_LOAD_PILOT=on ;;
  load-m1)
    run_square m1 BENCH_ARMS="$LOAD_M1" BENCH_REPEATS=1 BENCH_ORDER=cyclic BENCH_LOAD_PILOT=on ;;
  load-n1)
    run_square n1 BENCH_ARMS="$LOAD_N1" BENCH_REPEATS=1 BENCH_ORDER=cyclic BENCH_LOAD_PILOT=on ;;
  load-q1)
    # the design's arms, each twice on its own server, on the first two prompts: the runner sets LLAMA_TRACE=1
    # for each pilot server (bench/retest_runner.py `arm_env_of`), never for a run's
    run_square q1 BENCH_ARMS="$LOAD_Q1" BENCH_REPEATS="$Q_REPEATS" BENCH_ORDER=cyclic BENCH_LOAD_PILOT=on ;;
  load-p1)
    # each arm's first two prompts, and each MTP arm at two and four in flight the further prompts
    run_square p1 BENCH_ARMS="$LOAD_P1" BENCH_REPEATS=1 BENCH_ORDER=cyclic BENCH_LOAD_PILOT=on \
      BENCH_P_PILOT_LONG="$P_PILOT_LONG" ;;
  load-r1)
    # the twelve arms once each, each arm's first two prompts, and each MTP arm at two and four in flight
    # the further prompts, as Phase P's pilot
    run_square r1 BENCH_ARMS="$LOAD_R1" BENCH_REPEATS=1 BENCH_ORDER=cyclic BENCH_LOAD_PILOT=on \
      BENCH_P_PILOT_LONG="$R_PILOT_LONG" ;;
  load-s1|load-v1)
    # the sixteen arms (Phase V's twenty) once each, each arm's first two prompts of Phase H's file, and each MTP
    # arm at two and four in flight the further prompts, as Phase R's pilot
    run_square "$SRUN" BENCH_ARMS="$LOAD_S1" BENCH_REPEATS=1 BENCH_ORDER=cyclic BENCH_LOAD_PILOT=on \
      BENCH_P_PILOT_LONG="$S_PILOT_LONG" ;;
  load-j1)
    run_square j1 BENCH_ARMS="$LOAD_J1" BENCH_REPEATS=1 BENCH_ORDER=cyclic BENCH_LOAD_PILOT=on BENCH_PILOT_SET=j1 ;;
  load-k1)
    k_pilot ;;
  load-f1)
    # -lv 5 and the two debug variables for this pilot alone (retest_runner.py,
    # BENCH_GRAPH_DEBUG); they replace the run's -lv 4 in the runner's environment
    run_square f1 BENCH_ARMS="$LOAD_F1" BENCH_REPEATS=1 BENCH_ORDER=cyclic BENCH_LOAD_PILOT=on \
      BENCH_LOG_VERBOSITY=5 BENCH_GRAPH_DEBUG=on
    # an arm-run that crashed with an Xid 109 against its server runs once more,
    # in a run of its own (bench/f_control.py --retries, from the kernel log so far;
    # the cleanup writes the whole run's kernel.log over it)
    timeout "$OBS_TIMEOUT" sudo -n journalctl -k --since "$T_START" --no-pager -o short-iso > "$OUT/kernel.log" 2>&1 \
      || echo "KERNEL LOG UNAVAILABLE" > "$OUT/kernel.log"
    python3 bench/f_control.py --retries "$OUT" > "$OUT/retries_1.txt" 2> "$OUT/retries_1.err" \
      || die "no pilot retries chosen: $(cat "$OUT/retries_1.err" "$OUT/retries_1.txt" | tr '\n' ' ')"
    while read -r -u 3 arm; do
      run_square "f1_retry_$arm" BENCH_ARMS="$arm" BENCH_REPEATS=1 BENCH_ORDER=cyclic BENCH_LOAD_PILOT=on \
        BENCH_LOG_VERBOSITY=5 BENCH_GRAPH_DEBUG=on
    done 3< "$OUT/retries_1.txt" ;;
  0)
    run_square sq1 BENCH_ARMS="$ARMS" BENCH_REPEATS="$REPEATS" BENCH_ORDER=williams BENCH_SCHEDULE_SEED="$SEED"
    retry_round 1 retry
    retry_round 2 retry2
    retries_ran ;;
esac
fi
samplers_alive "at the end"
# the clock state again at the end; a run that ends in another state is not complete
expect_state "$OUT/gpu_state_after.txt" "at the end"
date -Iseconds > "$OUT/RUN_COMPLETE"
pilot_flatten
echo "done: $OUT"
