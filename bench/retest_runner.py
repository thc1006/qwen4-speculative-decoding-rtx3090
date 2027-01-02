"""Controlled speculative-decoding retest runner (2026-08-25 audit).

Fixes every protocol defect the audit found in the v1/v2/v3 harnesses:

  * one pinned binary for every arm, hashed into the manifest
    (v3 compared bcb5eeb64 against 67cb0d507 - ERRATA D4)
  * ABBA / interleaved arm ordering, not baseline-then-treatments
  * N repeats per arm, so a spread is run-to-run uncertainty (ERRATA B2)
  * full per-request capture: generated text, the reasoning channel, token IDs,
    stop reason, and the whole `timings` block (v1 kept only a 120-char head of
    `content` and discarded `reasoning_content`; Exp 2 kept nothing - ERRATA D3,
    A5). Token IDs come from `logprobs`, not from `return_tokens`: the OAI chat
    serialiser `to_json_oaicompat_chat()` emits only finish_reason / index /
    message / logprobs, so `return_tokens` is silently dropped on that endpoint.
    `probs_vector_to_json` emits `{"id": p.tok, ...}`, which is the id we keep.
    That list is near-complete rather than exact: `probs_output` drops the
    trailing stop-word tokens (`server-context.cpp:2036-2039`), so it can run a
    few short of `predicted_n`. Measured on this build: exact for some requests,
    2-5 short for others. `predicted_n` remains the authority for token counts;
    `tokens` is for inspecting what was actually generated. With
    BENCH_LOGPROBS=off no ids are asked for and `tokens` is None; the generated
    text is still kept.
  * the server's own log per arm at `-v` or `-lv 4`, so the drafter's honest
    `statistics draft:` counters survive (ERRATA A1)
  * a manifest recording argv, binary sha256, model sha256s, and GPU telemetry
    before and after each arm (ERRATA D5: the committed v2 script does not
    correspond to the committed v2 data)
  * every host-specific path is an environment variable

Everything is configured through the environment:

    LLAMA_SERVER_BIN   path to llama-server                    (required)
    MODEL_TARGET       target .gguf                            (required)
    MODEL_DRAFT        draft .gguf                             (optional)
    MODEL_DFLASH       DFlash drafter .gguf                    (optional)
    BENCH_GPU          CUDA_VISIBLE_DEVICES value              (default 0)
    BENCH_PORT         server port                             (default 18131)
    BENCH_OUT          output directory                        (default ./retest_out)
    BENCH_REPEATS      repeats of the full prompt set per arm  (default 3)
    BENCH_MAX_TOKENS   max_tokens per completion               (default 300)
    BENCH_ARMS         comma-separated arm names to run        (default: all)
    BENCH_FLAVOR       legacy | master  - speculative flag spelling (default legacy)
    BENCH_PROMPTS      v1 | extended | mtbench40 - which prompt set. Default v1,
                       the ten prompts every archived and v4 number rests on.
                       `extended` is twenty deliberately different ones,
                       including two real multi-turn exchanges, and exists to
                       test whether a result is a property of the v1 mix.
                       `mtbench40` is MT-Bench's first turns, five per category
                       (bench/prompts/MT_BENCH_SOURCE.txt), read only when chosen.
    BENCH_CTX          N  - context passed as -c, applied to every arm in the
                       run (default 16384). Lower it to buy headroom, but note
                       that with BENCH_FIT=on the fitter will reclaim what you
                       free unless BENCH_FIT_TARGET is raised too.
    BENCH_FIT_TARGET   MiB - passed as --fit-target when BENCH_FIT=on. The
                       margin the fitter leaves free per device; upstream default
                       is 1024, which is not enough room for a BF16 draft model
                       and its compute buffer.
    BENCH_FIT          on | off - drop the -ngl 999 pin so llama.cpp's memory
                       fitter can adjust unset parameters. Applied to every arm
                       in the run so placement policy stays constant.
    BENCH_CONCURRENCY  N  - keep N prompts in flight at once and add
                       --parallel N -cb to the server (default 1). BOTH halves
                       are needed: --parallel only ALLOCATES N slots, so a
                       client that waits for each reply before sending the next
                       leaves N-1 of them idle and measures nothing about
                       batching. Above 1 the honest metric changes: per-request
                       predicted_per_second is no longer system throughput, so
                       the runner records wall_s and aggregate_tok_s over the
                       whole prompt set - at every level, c=1 included, so the
                       two are comparable on one denominator. Upstream names
                       batching, not draft length, as the lever that could make
                       speculative decoding pay on a MoE target (ERRATA A9), and
                       this repository never tested it - the original README
                       listed it as an untested caveat.
    <arm>-c<N>         an arm's own concurrency, so two levels share one
                       invocation: --parallel N -cb and -c N x BENCH_CTX, N
                       requests in flight. Needs BENCH_CONCURRENCY=1 and
                       BENCH_PIN_SLOTS=on (see `parse_arm`).
    BENCH_THINK       on | off  - request-level thinking control (default on)
                       `off` sends chat_template_kwargs {"enable_thinking": false}.
                       Whether it took effect is VERIFIED per request and recorded
                       as `thinking_suppressed`; never assume it worked - /no_think
                       in the prompt text never did (ERRATA D2).

Run: python bench/retest_runner.py
"""
from __future__ import annotations

import hashlib
import concurrent.futures as cf
import http.client
import importlib.util
import json
import re
import socket
import os
import shlex
import queue
import signal
import subprocess
import random
import sys
import threading
import time
import types
import urllib.error
import urllib.request
import select
from pathlib import Path

# --------------------------------------------------------------- config ----

SERVER = os.environ.get("LLAMA_SERVER_BIN", "")
TARGET = os.environ.get("MODEL_TARGET", "")
DRAFT = os.environ.get("MODEL_DRAFT", "")
DFLASH = os.environ.get("MODEL_DFLASH", "")
# Qwen3.5/3.6 ship a multi-token-prediction head. `--mtp` on master's converter
# exports it as a standalone draft GGUF; nothing about that needed patching,
# it had simply never been run here. See RETEST_TODO.
MTP = os.environ.get("MODEL_MTP", "")
GPU = os.environ.get("BENCH_GPU", "0")
OUT = Path(os.environ.get("BENCH_OUT", "retest_out"))
# Every environment variable that changes what is measured is parsed here, and
# every one of them fails CLOSED. BENCH_THINK was given this treatment first,
# because a silent mismatch there is what made v2, v3 and Exp 2 unauditable
# (ERRATA D2). The rest kept `in ("on", "1", ...)`, which is the same defect
# with a different name: `BENCH_IGNORE_EOS=oen` selected off, an unknown
# BENCH_FLAVOR selected master, and BENCH_CONCURRENCY=0 was clamped to 1. A
# typo must stop the run before any GPU work, not produce a plausible matrix
# of the wrong treatment.
_TRUE = {"on", "1", "true", "yes", "enabled", "think_on"}
_FALSE = {"off", "0", "false", "no", "disabled", "none", "think_off"}


def request_options() -> dict:
    """What the manifest records about requests and the server's extra flags."""
    return {"logprobs": LOGPROBS, "cache_prompt": CACHE_PROMPT,
            "server_extra": SERVER_EXTRA, "log_args": LOG_ARGS, "pin_slots": PIN_SLOTS}


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    v = raw.strip().lower()
    if v in _TRUE:
        return True
    if v in _FALSE:
        return False
    sys.exit(f"{name}={raw!r} is not a recognised boolean; use one of "
             f"{sorted(_TRUE)} or {sorted(_FALSE)}")


def _env_int(name: str, default: int, low: int, high: int | None = None) -> int:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        v = default
    else:
        try:
            v = int(raw.strip())
        except ValueError:
            sys.exit(f"{name}={raw!r} is not an integer")
    if v < low or (high is not None and v > high):
        sys.exit(f"{name}={v} is out of range "
                 f"[{low}, {'inf' if high is None else high}]")
    return v


def _env_choice(name: str, default: str, allowed: tuple[str, ...]) -> str:
    v = os.environ.get(name, default).strip().lower()
    if v not in allowed:
        sys.exit(f"{name}={v!r} is not one of {sorted(allowed)}")
    return v


PORT = _env_int("BENCH_PORT", 18131, 1, 65535)
REPEATS = _env_int("BENCH_REPEATS", 3, 1)
MAX_TOKENS = _env_int("BENCH_MAX_TOKENS", 300, 1)
IGNORE_EOS = _env_bool("BENCH_IGNORE_EOS", False)
# `BENCH_IGNORE_EOS` is a RUN-level treatment: it applies to every arm. That is
# what run V used, and it is why run V cannot separate the treatment from the
# invocation - the freerun matrix ran first and the hard-cap matrix afterwards,
# sixteen minutes later, and A16 finds a DFlash-specific invocation effect of
# the same size as the shift it reported (ERRATA A17).
#
# An arm whose name ends with BENCH_HARDCAP_SUFFIX takes its SERVER FLAGS from
# the base name and sends `ignore_eos` on its own requests. Both modes then sit
# in one balanced square, in one invocation, adjacent in time, so the contrast
# is within-invocation and whatever state the drafter is in applies to both.
HARDCAP_SUFFIX = os.environ.get("BENCH_HARDCAP_SUFFIX", "").strip()

# Pinning, the same shape one dimension over. An arm whose name ends with
# BENCH_PIN_SUFFIX takes its SERVER FLAGS from the base name and is launched on
# BENCH_PIN_ALT_CPUS; every other arm is launched on BENCH_PIN_CPUS. Both sides
# are pinned, because "pinned against unpinned" compares two things at once.
#
# It exists because nothing here could pin anything, and on a hybrid processor
# that made core placement an uncontrolled variable of the right size to explain
# ERRATA A16: the bench host's slow cores run about a quarter below its fast
# ones, and no run in this repository records which kind anything ran on.
#
# `taskset` execs in place, so the pid the driver waits on is still the server's.
PIN_SUFFIX = os.environ.get("BENCH_PIN_SUFFIX", "").strip()
PIN_CPUS = os.environ.get("BENCH_PIN_CPUS", "").strip()
PIN_ALT_CPUS = os.environ.get("BENCH_PIN_ALT_CPUS", "").strip()
# An explicit thread count, because a cpuset changes how many threads llama.cpp
# picks for itself: pinning to eight of thirty-two would change placement AND
# thread count together, and the contrast would name neither.
THREADS = os.environ.get("BENCH_THREADS", "").strip()
if PIN_SUFFIX and not re.fullmatch(r"[A-Za-z0-9_.-]+", PIN_SUFFIX):
    sys.exit(f"BENCH_PIN_SUFFIX={PIN_SUFFIX!r} is not a name an arm may have; it "
             f"becomes part of a treatment identity and of a filename")
for _n, _v in (("BENCH_PIN_CPUS", PIN_CPUS), ("BENCH_PIN_ALT_CPUS", PIN_ALT_CPUS)):
    # it goes on a command line, so it is held to what a cpu list may contain
    if _v and not re.fullmatch(r"\d+(?:[-,]\d+)*", _v):
        sys.exit(f"{_n}={_v!r} is not a taskset cpu list")
if THREADS and not re.fullmatch(r"\d+", THREADS):
    sys.exit(f"BENCH_THREADS={THREADS!r} is not a thread count")
# The threadpool's other two parameters, which this runner could not express until
# 2026-10-03 and which have defaults that are not neutral. `llama-server --help`
# from the build the runs record, 3737e413, prints `--poll <0...100>` with
# default 50 and `--cpu-strict <0|1>` with default 0, and `ggml_threadpool_params_init`
# is where those come from. 50 is 1024 * 128 * 50 `PAUSE` iterations per worker per
# wait before it sleeps, so "unset" is a loud condition rather than a quiet one.
# They are recorded whether or not they are passed: an absent named field is what
# makes the absence visible, and argv alone never prompted anyone to look.
POLL = os.environ.get("BENCH_POLL", "").strip()
CPU_STRICT = os.environ.get("BENCH_CPU_STRICT", "").strip()
if POLL and not (re.fullmatch(r"\d+", POLL) and 0 <= int(POLL) <= 100):
    sys.exit(f"BENCH_POLL={POLL!r} is not a polling level in 0..100")
if CPU_STRICT and CPU_STRICT not in ("0", "1"):
    sys.exit(f"BENCH_CPU_STRICT={CPU_STRICT!r} is not 0 or 1")
if CPU_STRICT == "1":
    # Refused, and not because of taskset. Strict placement walks
    # `params.cpuparams.cpumask`, which only `--cpu-mask` fills; `taskset` sets the
    # PROCESS affinity and leaves that mask all zero. In ggml,
    # `ggml_thread_cpumask_is_valid` (ggml-cpu.c:2682) is true only if some bit is
    # set, and affinity is applied only when it is (3211), so with no `--cpu-mask`
    # the strict branch has nothing to walk and the flag is a complete no-op. This
    # runner passes no `--cpu-mask`, so accepting 1 would record a treatment that
    # did not happen, which is the defect this file exists to remove. The knob is
    # here so the VALUE is recorded; raising it needs `--cpu-mask` first.
    sys.exit("BENCH_CPU_STRICT=1 does nothing without --cpu-mask, which this "
             "runner does not pass: it would be recorded as on and have no effect")
if (PIN_CPUS or PIN_ALT_CPUS) and not THREADS:
    sys.exit("pinning without BENCH_THREADS would change the cpu set and the "
             "thread count in one step, so the contrast would name neither")
if PIN_ALT_CPUS and not PIN_SUFFIX:
    sys.exit("BENCH_PIN_ALT_CPUS needs BENCH_PIN_SUFFIX to say which arms get it")
if PIN_SUFFIX and PIN_CPUS and not PIN_ALT_CPUS:
    # The hole this closes: with a suffix and one cpu set, the suffixed arms fell
    # through to an empty set and ran UNPINNED while the manifest said pinning
    # was on. That is pinned against unpinned, which changes the cpu set and
    # whether there is one at all, and it is the confound the other checks here
    # exist to prevent. Both sides of a pinning contrast are pinned or neither is.
    sys.exit(f"BENCH_PIN_SUFFIX={PIN_SUFFIX!r} and BENCH_PIN_CPUS are set and "
             f"BENCH_PIN_ALT_CPUS is not, so '<arm>{PIN_SUFFIX}' would run "
             f"unpinned against a pinned twin: two changes, one contrast")
# The suffix becomes part of a treatment identity and of a filename. Left
# unconstrained it could carry a path separator, `..`, or a name that collides
# with a real arm, and the first two would place an arm-run outside the run
# directory. Restrict it to what an arm name may contain.
if HARDCAP_SUFFIX:
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", HARDCAP_SUFFIX):
        sys.exit(f"BENCH_HARDCAP_SUFFIX={HARDCAP_SUFFIX!r} must match "
                 r"[A-Za-z0-9_.-]+; it names files and treatments")
    if HARDCAP_SUFFIX in (".", ".."):
        sys.exit(f"BENCH_HARDCAP_SUFFIX={HARDCAP_SUFFIX!r} is a path component")
# the raw string is kept for the manifest: "what was asked for" and "what was
# run" are different records, and D2 was a mismatch between them
_THINK_RAW = os.environ.get("BENCH_THINK", "on")
THINK = "on" if _env_bool("BENCH_THINK", True) else "off"
CONCURRENCY = _env_int("BENCH_CONCURRENCY", 1, 1)
# Whether requests carry `logprobs` (the token ids) and what they say about the
# server's prompt cache. `default` sends no cache_prompt field.
LOGPROBS = _env_bool("BENCH_LOGPROBS", True)
# At concurrency 1 the runner passed no --parallel, and llama-server then opens
# four slots. BENCH_PIN_SLOTS=on passes --parallel 1 there instead.
PIN_SLOTS = _env_bool("BENCH_PIN_SLOTS", False)
CACHE_PROMPT = _env_choice("BENCH_CACHE_PROMPT", "default", ("default", "on", "off"))
ORDER_MODE = _env_choice("BENCH_ORDER", "latin",
                         ("latin", "cyclic", "mirrored", "williams"))
# `williams` randomises its row order; the seed is recorded so the schedule is
# reproducible from the manifest alone.
SCHEDULE_SEED = _env_int("BENCH_SCHEDULE_SEED", 0, low=0, high=2**31 - 1)
# Pinning -ngl 999 makes llama.cpp's memory fitter abort ("n_gpu_layers already
# set by user to 999, abort") instead of adjusting the parameters the caller
# left unset. That is why the BF16 DFlash drafter appeared not to fit: with -ngl
# unset the same drafter loads at the full 16384 context. BENCH_FIT=on drops the
# pin for EVERY arm in a run, so the placement policy stays constant across the
# comparison instead of differing between the arm that needed it and the rest.
FIT = _env_bool("BENCH_FIT", False)

# v1's fixed server flags, kept verbatim so the retest stays comparable.
# Context is a run-level control, not a constant. With the BF16 DFlash drafter
# resident at -c 16384 the card peaks at 23946 MiB of 24576 - 630 MiB spare, and
# allocations of 120 MiB have still failed there. Lowering the context for EVERY
# arm in a run, baseline included, buys headroom without making the arms
# incomparable; it does make absolute rates incomparable ACROSS runs, so a run
# that changes it needs its own baseline, which is why every matrix here carries
# one.
CTX = os.environ.get("BENCH_CTX", "16384").strip()
# --fit-target is the margin the fitter leaves free per device, default 1024 MiB.
# That default is why DFlash arms die at the edge: the fitter sizes the TARGET to
# leave 1024 MiB, and then the drafter has to live inside that margin - a BF16
# DFlash drafter plus its compute buffer does not fit in 1 GiB, so the run peaks
# at 23.9 GiB of 24 GiB and whether an arm survives is decided by whether the
# previous arm's memory came back in time. Lowering -c does not help, because the
# fitter simply takes the freed memory back; raising the margin does.
FIT_TARGET = os.environ.get("BENCH_FIT_TARGET", "").strip()
# `-v` logs everything, and at a274a3948 a speculative arm writes more lines per
# token than a plain one, formatted on the decoding thread. BENCH_LOG_VERBOSITY=4
# replaces it with `-lv 4`; unset keeps `-v`, as before. 4 is the only level
# allowed: the lines server_identity() reads (`build N (commit)` at
# common/common.cpp:424, `loaded meta data` through common/log.cpp:551) and the
# drafter's `statistics` line (common/speculative.cpp:3749) are printed at
# trace, level 4, so below it every arm-run would lose its identity. 5, debug,
# is Phase F's load pilot's level alone (BENCH_GRAPH_DEBUG, below): the CUDA
# graph lines it counts are debug lines (common/log.cpp:548-565).
_LV = os.environ.get("BENCH_LOG_VERBOSITY", "").strip()
if _LV and _LV not in ("4", "5"):
    sys.exit(f"BENCH_LOG_VERBOSITY={_LV!r}: only 4 keeps the lines the runner reads")
LOG_ARGS = ["-lv", _LV] if _LV else ["-v"]
# The target's K/V cache type, every arm's. q8_0 is every phase's up to F; Phase
# G runs f16 (PREREGISTRATION.md, Phase G, "Arms"). The flags stay in argv either
# way, so the argv states the type; the `--kv-fp16` sentinel below drops them.
KV = _env_choice("BENCH_KV", "q8_0", ("q8_0", "f16"))
COMMON_ARGS_PINNED = [
    "-ngl", "999", "-c", CTX, "--jinja",
    "-fa", "on", "-ctk", KV, "-ctv", KV,
    "--no-webui", *LOG_ARGS,
]
COMMON_ARGS = ([a for i, a in enumerate(COMMON_ARGS_PINNED)
                if not (a == "-ngl" or (i > 0 and COMMON_ARGS_PINNED[i - 1] == "-ngl"))]
               if FIT else COMMON_ARGS_PINNED)
# The memory fitter (`--fit`) is on by default. At a274a3948 it still gives up
# when -ngl is pinned (`common/fit.cpp:551`, "n_gpu_layers already set by user
# ... abort"), as the comment above describes, so with -ngl 999 it changes
# nothing. `--fit off` puts that in argv instead of relying on it.
if not FIT:
    COMMON_ARGS = COMMON_ARGS + ["--fit", "off"]
# Qwen4-35B-A3B's per-layer n-gram table (`per_layer_token_embd`, 11.52 GB at
# IQ4_NL) does not fit beside the other weights on a 24 GB card. BENCH_ENGRAM
# says how it is read. It is an input-layer tensor, and llama.cpp keeps those on
# the CPU whatever `-ngl` says; `-ot per_layer_token_embd=CPU` restates that so
# that argv shows it. `ram` passes `--lazy-mode off`: the whole table is mapped
# and prefetched at load, though the pages stay evictable (mmap, no mlock).
# `lazy` passes `--lazy-mode on`: rows are prefetched per ubatch as they are
# needed. `none` passes neither, and llama.cpp then uses `--lazy-mode auto`,
# which is on for tensors over 4 GiB, so it reads this table lazily: checked on
# 2026-12-05, Qwen4 UD-IQ4_XS loaded with `-ngl 999 --fit off` and neither flag.
# `copy` passes `--load-mode none --lazy-mode off`: no mapping, the table read
# into process memory at load, as phases L2 and L3 ran llama-bench
# (`-lm none -lzm off`, L2's `read_lzmoff`).
ENGRAM = _env_choice("BENCH_ENGRAM", "none", ("none", "ram", "lazy", "copy"))
ENGRAM_ARGS = {
    "none": [],
    "ram": ["-ot", "per_layer_token_embd=CPU", "--lazy-mode", "off"],
    "lazy": ["-ot", "per_layer_token_embd=CPU", "--lazy-mode", "on"],
    "copy": ["-ot", "per_layer_token_embd=CPU", "--load-mode", "none", "--lazy-mode", "off"],
}[ENGRAM]
COMMON_ARGS = COMMON_ARGS + ENGRAM_ARGS
# Server flags every arm of a run gets, so that what a speculative arm does by
# default is written down for all arms alike (slots, prompt cache, the draft
# context's cache type). Split like a shell would; empty adds nothing. They go
# after the common flags and before an arm's own. A flag the runner sets or
# records itself is refused: llama.cpp takes the last of a repeated flag, so the
# server would run one value while the manifest named another.
SERVER_EXTRA = shlex.split(os.environ.get("BENCH_SERVER_EXTRA", ""))
_RESERVED = {"-m", "--model", "--host", "--port", "-t", "--threads", "-tb", "--threads-batch",
             "-c", "--ctx-size", "-ngl", "--gpu-layers", "--n-gpu-layers", "--fit", "--fit-target",
             "-ctk", "-ctv", "--cache-type-k", "--cache-type-v", "-fa", "--flash-attn",
             "-v", "--verbose", "--log-verbose", "-lv", "--verbosity", "--log-verbosity",
             "-np", "--parallel", "-cb", "--cont-batching", "--poll", "--poll-batch",
             "--cpu-strict", "-ot", "--override-tensor", "-lm", "--load-mode", "-lzm",
             "--lazy-mode", "-md", "--model-draft", "--spec-type", "--spec-draft-n-max",
             "--spec-draft-n-min", "--jinja", "--no-webui"}
_clash = sorted({a.split("=", 1)[0] for a in SERVER_EXTRA} & _RESERVED)
if _clash:
    sys.exit(f"BENCH_SERVER_EXTRA sets {', '.join(_clash)}, which the runner sets or records "
             f"itself; the manifest would name a value the server did not run")
COMMON_ARGS = COMMON_ARGS + SERVER_EXTRA

# The BOS key the draft GGUF never received: Qwen/Qwen3.5-0.8B has no
# generation_config.json upstream (HTTP 404), so convert_hf_to_gguf wrote no
# tokenizer.ggml.bos_token_id and llama.cpp substitutes the hard-coded GPT-2
# legacy default 11. common_speculative_are_compatible then compares 248044
# against 11 and disables matched-vocabulary speculation - over a field that
# neither model uses, since both set add_bos_token = false. See ERRATA A2.
BOS_OVERRIDE = ["--override-kv", "tokenizer.ggml.bos_token_id=int:248044"]

# v1's ten prompts. `zh_cn` is renamed to its correct script (ERRATA C2);
# the multi_turn tags are kept but are two independent single-turn requests,
# which is exactly what the historical harness measured (ERRATA C3).
PROMPTS: list[tuple[str, str, str]] = [
    ("short_greet",  "You are a friendly desk robot.", "Hey there!"),
    ("short_q",      "You are a friendly desk robot.", "How's your day going?"),
    ("medium_chat",  "You are a friendly desk robot.",
     "What do you think about humans writing code for you?"),
    ("medium_rec",   "You are a friendly desk robot.",
     "Earlier the user said their name is Hctsai. What did they tell you?"),
    ("reasoning",    "You solve problems step by step.",
     "If a train leaves Paris at 2pm going 120km/h and another leaves Berlin at 3pm "
     "going 80km/h on a 1000km track towards each other, where do they meet? "
     "Think briefly step by step."),
    ("long_explain", "You teach patiently.",
     "Explain to a curious 10-year-old what makes a rainbow form, in 4 to 6 sentences."),
    ("code_small",   "You write Python.",
     "Write a short Python function that takes a list of ints and returns only the "
     "primes, with a quick comment."),
    ("multi_turn_1", "You are a friendly desk robot.",
     "Let's play a game. Pick a random number between 1 and 100 and tell me."),
    ("multi_turn_2", "You are a friendly desk robot.",
     "What is your favorite kind of music and why? Give two concrete examples."),
    ("zh_hant",      "你是桌面機器人。", "請用一到兩句話介紹你自己。"),
]

# P0-1: the decisive A/B. Identical binary, identical draft file, identical
# flags - the only difference is whether the compatibility gate sees a matching
# BOS id, i.e. whether speculation runs on the token-translation fallback.
#
# llama.cpp renamed the speculative arguments after bcb5eeb64:
#   --draft-max -> --spec-draft-n-max ,  --draft-min -> --spec-draft-n-min
# BENCH_FLAVOR selects the spelling. `-md` and `-ngld` are accepted by both.
FLAVOR = _env_choice("BENCH_FLAVOR", "legacy", ("legacy", "master"))
_NMAX, _NMIN = (("--draft-max", "--draft-min") if FLAVOR == "legacy"
                else ("--spec-draft-n-max", "--spec-draft-n-min"))
# On post-merge master `--spec-type` defaults to `none`: passing `-md` alone
# loads the draft model and then never speculates (verified 2026-08-25 -
# zero `generate_draft` calls, draft_n = 0 on every request). At bcb5eeb64
# `-md` was sufficient. The explicit type is required on master.
_SPEC_TYPE = [] if FLAVOR == "legacy" else ["--spec-type", "draft-simple"]
_DRAFT_ARGS = ["-md", "{DRAFT}", "-ngld", "99", _NMAX, "8", _NMIN, "4"] + _SPEC_TYPE

# An arm may carry the sentinel "--kv-fp16", which is not a llama.cpp flag: the
# runner strips it and drops `-ctk q8_0 -ctv q8_0` from COMMON_ARGS for that arm.
# It exists because the v1 matrix has an `ngcache-kv-fp16` row with no matched
# no-speculation fp16-KV control, so that row cannot separate a speculation
# effect from a KV-precision effect (ERRATA B7).
# Every number in the v4 tier rests on the ten prompts above - 226 arm-runs of
# them. A result that is an artefact of that particular mix would be invisible
# across all of them, because they all share it. PROMPTS_EXTENDED is a second,
# deliberately different set: longer inputs, structured output, four languages,
# arithmetic, and two genuinely multi-turn exchanges rather than the v1 set's
# two independent single-turn requests. Select with BENCH_PROMPTS=extended;
# the default is unchanged so every historical comparison still joins.
PROMPTS_EXTENDED: list[tuple[str, str, object]] = [
    # --- long input, short output: the shape a summariser has ---------------
    ("summarise_long", "You summarise accurately and briefly.",
     "Summarise the following in exactly three sentences.\n\n"
     "The Gated DeltaNet layer replaces softmax attention with a linear "
     "recurrence whose state is updated by a delta rule, so the cost of "
     "generating a token does not grow with the length of the context. The "
     "trade-off is that the state is a fixed-size summary, so information that "
     "is not written into it is unrecoverable. Hybrid models interleave a small "
     "number of full-attention layers among the recurrent ones to recover exact "
     "recall where it matters. In practice the interleaving ratio is chosen "
     "empirically, and the resulting model behaves like a recurrent network for "
     "throughput purposes and like a transformer for recall on the layers that "
     "keep full attention. Serving such a model complicates any technique that "
     "needs to roll a sequence back, because the recurrent state cannot be "
     "truncated in place the way a key-value cache can."),
    # --- structured, low-entropy output -------------------------------------
    ("json_schema", "You output JSON and nothing else.",
     "Emit a JSON object describing a job queue: keys name, version, and "
     "queues (array). Each queue has name, max_retries, visibility_timeout_s, "
     "and dead_letter (string or null). Include queues named ingest, transcode "
     "and notify."),
    ("sql_report", "You write PostgreSQL.",
     "Write a query returning, per month of 2026, the number of distinct users "
     "who placed at least two orders that month. Tables: orders(id, user_id, "
     "placed_at, total_cents). Comment each clause."),
    ("regex_explain", "You explain precisely.",
     "What does the regular expression ^(?!.*--)[a-z0-9](?:[a-z0-9-]{0,61}"
     "[a-z0-9])?$ match, and what does the negative lookahead add? Answer in "
     "four or five sentences."),
    # --- code, three languages ----------------------------------------------
    ("code_rust", "You write idiomatic Rust.",
     "Write a function that takes &[u8] and returns Result<String, Utf8Error> "
     "containing the input hex-encoded, without allocating per byte. Include a "
     "doc comment."),
    ("code_python", "You write Python with type hints.",
     "Write a context manager `timed(label)` that logs the wall-clock duration "
     "of the block at DEBUG level, and re-raises any exception unchanged after "
     "logging the duration."),
    ("code_bash", "You write portable shell.",
     "Write a POSIX sh function that retries a command up to N times with "
     "exponential backoff, printing each attempt to stderr, and returns the "
     "command's final exit status."),
    # --- arithmetic and multi-step reasoning --------------------------------
    ("arithmetic", "You compute carefully and show your work.",
     "A server writes 82.079 MiB of state 772 times and reads back 82.08 MiB "
     "709 times during a 123.9-second run. How many GiB moved in total, and "
     "what fraction of a 936 GB/s memory bandwidth does that represent if it "
     "were spread evenly? Show the steps."),
    ("logic_puzzle", "You reason step by step.",
     "Five benchmark runs A-E finished in some order. C did not finish first or "
     "last. A finished immediately before E. B finished after D but before C. "
     "What was the order? Explain each deduction."),
    # --- four languages ------------------------------------------------------
    ("zh_hant_long", "你是一位技術寫作者,使用臺灣繁體中文。",
     "請用四到六句話說明:為什麼在混合式遞迴模型上,推測解碼的回滾成本會比在純"
     "注意力模型上高?請避免使用簡體字詞彙。"),
    ("ja_explain", "あなたは簡潔な技術ライターです。",
     "投機的デコーディングにおける「受理率」と「実効速度」が必ずしも一致しない"
     "理由を、三文から四文で説明してください。"),
    ("de_explain", "Du schreibst präzise technische Erklärungen.",
     "Erkläre in vier Sätzen, warum ein separates Entwurfsmodell auf einem "
     "Mixture-of-Experts-Ziel teurer sein kann, als die Intuition nahelegt."),
    ("fr_explain", "Tu écris des explications techniques concises.",
     "Explique en quatre phrases la différence entre l'auto-spéculation et la "
     "spéculation avec un modèle de brouillon distinct."),
    # --- genuinely multi-turn, which the v1 set never was --------------------
    ("multiturn_real_1", "You are a careful assistant with a long memory.",
     [{"role": "user", "content": "I'm benchmarking a 35B MoE model on a single 24 GB card."},
      {"role": "assistant", "content": "Understood. What are you measuring?"},
      {"role": "user", "content": "Decode throughput with and without speculative decoding."},
      {"role": "assistant", "content": "Noted. Anything else I should keep in mind?"},
      {"role": "user", "content": "Yes - the draft model has to fit in what's left. "
                                  "Given all that, what should I watch out for first?"}]),
    ("multiturn_real_2", "You are a careful assistant with a long memory.",
     [{"role": "user", "content": "My name is Hctsai and my card is an RTX 3090."},
      {"role": "assistant", "content": "Got it, Hctsai."},
      {"role": "user", "content": "The target model is 21 GB on disk."},
      {"role": "assistant", "content": "That is most of the card."},
      {"role": "user", "content": "Remind me what I told you about myself and the hardware, "
                                  "then say what headroom is left."}]),
    # --- open-ended prose, high entropy -------------------------------------
    ("creative", "You write vividly and briefly.",
     "Write a six-line poem about a benchmark that disproves its own author. "
     "Do not use the word 'irony'."),
    ("opinion", "You give balanced, concrete answers.",
     "Is it reasonable to publish a benchmark that retracts its own headline? "
     "Give the strongest argument on each side, in about six sentences."),
    # --- instruction-following edge cases -----------------------------------
    ("constrained", "You follow formatting instructions exactly.",
     "List exactly seven differences between a recurrent state and a key-value "
     "cache. Number them 1 to 7. Each item must be one sentence and must not "
     "contain a comma."),
    ("refusal_adjacent", "You are helpful and precise.",
     "Explain how speculative decoding could be used to fingerprint which model "
     "a server is running, and what a server operator could do about it."),
    ("terse", "You answer in as few words as possible.",
     "What is the break-even draft acceptance rate for a drafter that costs one "
     "quarter of a target forward pass and drafts two tokens per round? Show the "
     "expression, then the number."),
]

def _mtbench40() -> list[tuple[str, str, str]]:
    """MT-Bench's first turns, five per category: the lowest question_ids.

    The file is FastChat's, unchanged (bench/prompts/MT_BENCH_SOURCE.txt). MT-Bench
    has no system prompt; the runner always sends one, so it is the same neutral
    sentence for every question.
    """
    path = Path(__file__).resolve().parent / "prompts" / "mt_bench_question.jsonl"
    qs = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    cats: list[str] = []
    for q in qs:
        if q["category"] not in cats:
            cats.append(q["category"])
    out = []
    for c in cats:
        for q in sorted((q for q in qs if q["category"] == c), key=lambda q: q["question_id"])[:5]:
            out.append((f"mt{q['question_id']}_{c}", "You are a helpful assistant.", q["turns"][0]))
    return out


# Phase G's long prompts (PREREGISTRATION.md, Phase G, "Material" and
# "Prompts"; bench/G_HARNESS.md, item 1): the files bench/g_prompts.py built in
# bench/g_build/prompts/, each checked against bench/g_prompts_manifest.json,
# whose own sha256 must be the one the driver read from the registration. The
# top level follows BENCH_CTX, 1,024 tokens under it. The memory fallback's
# contexts read their own manifest and prompt files (bench/g_prompts.py's
# manifest_path and prompts_dir): bench/g_prompts_manifest_<ctx>.json and
# bench/g_build/prompts_<ctx>/.
G_TOP = {"131072": 130048, "122880": 121856, "114688": 113664}
G_CTX_REGISTERED = "131072"
# Phase J (PREREGISTRATION.md, Phase J; bench/J_HARNESS.md, item 2): Phase G's long
# prompts at 65,536 and the top level alone, streamed but the -nostream arm's, on the
# #33778 build and two model files. BENCH_STREAM=on with BENCH_PROMPTS=longctx is Phase
# J's and no other phase's; it is read here, before the prompts are built. Its contexts
# are 114,688 and the memory fallback's 106,496, each with its own manifest and files.
J_LONG = (os.environ.get("BENCH_PROMPTS", "v1").strip().lower() == "longctx"
          and _env_bool("BENCH_STREAM", False))
J_TOP = {"114688": 113664, "106496": 105472}
J_LEVELS_LOW = (65536,)
if J_LONG:
    G_TOP = dict(J_TOP)


def g_manifest_name(ctx: str) -> str:
    """The prompts' manifest of a run at -c ctx, in bench/."""
    return "g_prompts_manifest.json" if ctx == G_CTX_REGISTERED else f"g_prompts_manifest_{ctx}.json"


def g_prompts_dirname(ctx: str) -> str:
    """The prompt files' directory of a run at -c ctx, in bench/g_build/."""
    return "prompts" if ctx == G_CTX_REGISTERED else f"prompts_{ctx}"


G_LOW_LEVELS = (1024, 16384, 65536)
# the rows of the 4 x 4 Williams square over the levels, document by document
G_WILLIAMS_ROWS = (0, 2, 1, 3, 2, 0, 3, 1)
# per tag: doc (b1 .. c4), doc_id (g_sources.json's), level, expected_tokens
# (the manifest's n_tokens.on), user_start, limit_s; filled by `_longctx`
G_META: dict[str, dict] = {}
G_MANIFEST: dict = {}
G_MANIFEST_SHA = ""
# every tag of the registered list, before BENCH_ONLY_TAGS narrows it
G_ALL_TAGS: list[str] = []
G_PILOT_SET = os.environ.get("BENCH_PILOT_SET", "").strip().lower()
# the load pilot's list a longctx run sends: Phase G's, or Phase J's
PILOT_SET_OF = "j1" if J_LONG else "g1"
G_ONLY_TAGS = [t.strip() for t in os.environ.get("BENCH_ONLY_TAGS", "").split(",") if t.strip()]


def williams_base_rows(n: int) -> list[list[int]]:
    """The runner's Williams construction over 0..n-1, rows in order, unshuffled:
    first row 0, n-1, 1, n-2, ..., each next row the previous one shifted by one."""
    first, lo, hi = [], 0, n - 1
    while lo <= hi:
        first.append(lo)
        lo += 1
        if lo <= hi:
            first.append(hi)
            hi -= 1
    return [[(x + i) % n for x in first] for i in range(n)]


def g_doc_order(sources: dict) -> list[tuple[str, str]]:
    """(short name, document id) in the registered order b1 c1 b2 c2 b3 c3 b4 c4:
    books and code documents each in bench/g_sources.json's order."""
    books = [d["id"] for d in sources["documents"] if d["kind"] == "book"]
    code = [d["id"] for d in sources["documents"] if d["kind"] == "code"]
    if len(books) != 4 or len(code) != 4:
        sys.exit(f"bench/g_sources.json lists {len(books)} books and {len(code)} code documents, not 4 and 4")
    out = []
    for i in range(4):
        out += [(f"b{i + 1}", books[i]), (f"c{i + 1}", code[i])]
    return out


def g_expected_batch_starts(n: int, user_start: int, server_model: dict) -> list[int]:
    """Where llama-server starts each batch of a fresh prompt of n tokens: at 0,
    at the user message's start, every n_batch after it, and n_batch-capped
    checkpoint offsets before the end (0, 24, every 2,048 after 24 below
    n - 516, n - 516 and n - 4 at the default n_ubatch). Computed from the
    manifest's `server_model`, as bench/g_prompts.py's `server_batches` walks it."""
    nb = int(server_model["n_batch"])
    offs = [min(nb, int(o)) for o in server_model["checkpoint_offsets"]]
    starts, pos = [], 0
    while pos < n:
        starts.append(pos)
        start = pos
        while pos < n and pos - start < nb:
            pos += 1
            if pos == user_start:
                break
            if any(n == pos + o for o in offs):
                break
    return starts


def parse_request_limits(raw: str, levels: list[int]) -> dict[int, int]:
    """BENCH_REQUEST_LIMITS, `LEVEL:SECONDS,...`: one positive whole number of
    seconds for each level, and no other level."""
    out: dict[int, int] = {}
    for part in raw.split(","):
        m = re.fullmatch(r"\s*([1-9][0-9]*):([1-9][0-9]*)\s*", part)
        if not m:
            sys.exit(f"BENCH_REQUEST_LIMITS={raw!r}: {part!r} is not LEVEL:SECONDS")
        lv, sec = int(m.group(1)), int(m.group(2))
        if lv in out:
            sys.exit(f"BENCH_REQUEST_LIMITS={raw!r} gives level {lv} twice")
        out[lv] = sec
    if sorted(out) != sorted(levels):
        sys.exit(f"BENCH_REQUEST_LIMITS={raw!r} gives levels {sorted(out)}, not this run's {sorted(levels)}")
    return out


def _longctx() -> list[tuple[str, str, str]]:
    """The 32 requests of an arm-run in the registered order, or the load pilot's
    list (BENCH_PILOT_SET=g1), or the tags BENCH_ONLY_TAGS names, in that order."""
    global G_MANIFEST, G_MANIFEST_SHA
    here = Path(__file__).resolve().parent
    if CTX not in G_TOP:
        sys.exit(f"BENCH_PROMPTS=longctx: BENCH_CTX={CTX!r} is not one of {', '.join(G_TOP)}")
    mname = f"bench/{g_manifest_name(CTX)}"
    mfile = here / g_manifest_name(CTX)
    if not mfile.is_file():
        sys.exit(f"{mname} does not exist: BENCH_CTX={CTX} needs its prompts' manifest "
                 f"(python3 bench/g_prompts.py manifest --ctx {CTX})")
    raw = mfile.read_bytes()
    want = os.environ.get("BENCH_PROMPT_MANIFEST_SHA", "").strip().lower()
    if not re.fullmatch(r"[0-9a-f]{64}", want):
        sys.exit("BENCH_PROMPTS=longctx needs BENCH_PROMPT_MANIFEST_SHA, the registered sha256 of "
                 f"{mname}, as 64 hex digits")
    # hashlib here: this runs at import, before the helpers below are defined
    G_MANIFEST_SHA = hashlib.sha256(raw).hexdigest()
    if G_MANIFEST_SHA != want:
        sys.exit(f"{mname} has sha256 {G_MANIFEST_SHA}, not the registered {want}")
    man = json.loads(raw)
    G_MANIFEST = man
    levels = [*G_LOW_LEVELS, G_TOP[CTX]]
    # Phase J: Phase G's order with the requests at 1,024 and 16,384 left out
    kept = [*J_LEVELS_LOW, G_TOP[CTX]] if J_LONG else levels
    # every prompt file built must be the manifest's, byte for byte
    pdir = here / "g_build" / g_prompts_dirname(CTX)
    by_file = {p["file"]: p for p in man["prompts"]}
    built = sorted(pdir.glob("*.json")) if pdir.is_dir() else []
    for f in built:
        if f.name not in by_file:
            sys.exit(f"{f} is not in {mname}")
        if hashlib.sha256(f.read_bytes()).hexdigest() != by_file[f.name]["file_sha256"]:
            sys.exit(f"{f} does not have the manifest's sha256 {by_file[f.name]['file_sha256']}")
    sources = json.loads((here / "g_sources.json").read_text(encoding="utf-8"))
    rows = williams_base_rows(len(levels))
    out = []
    for (short, doc_id), r in zip(g_doc_order(sources), G_WILLIAMS_ROWS):
        for li in rows[r]:
            level = levels[li]
            if level not in kept:
                continue
            p = next((x for x in man["prompts"] if x["doc"] == doc_id and x["length"] == level), None)
            if p is None:
                sys.exit(f"{mname} has no prompt for {doc_id} at {level}")
            f = pdir / p["file"]
            if not f.is_file():
                sys.exit(f"{f} is not built: run python3 bench/g_prompts.py build"
                         + ("" if CTX == G_CTX_REGISTERED else f" --ctx {CTX}"))
            body = json.loads(f.read_text(encoding="utf-8"))
            tag = f"g_{short}_{level}"
            G_META[tag] = {"doc": short, "doc_id": doc_id, "level": level,
                           "expected_tokens": int(p["n_tokens"]["on"]),
                           "user_start": int(p["user_start"]["on"])}
            out.append((tag, body["system"], body["user"]))
    G_ALL_TAGS[:] = [t for t, _, _ in out]
    if G_PILOT_SET:
        if G_PILOT_SET != PILOT_SET_OF:
            sys.exit(f"BENCH_PILOT_SET={G_PILOT_SET!r} is not {PILOT_SET_OF}")
        if G_ONLY_TAGS:
            sys.exit("BENCH_PILOT_SET and BENCH_ONLY_TAGS are never combined")
        by_tag = {t: (t, s, u) for t, s, u in out}
        top = G_TOP[CTX]
        if J_LONG:
            # Phase J's load pilot: b1 at 65,536, b1 and c1 at the top level, b1 at 65,536 again
            want_tags, again = ["g_b1_65536", f"g_b1_{top}", f"g_c1_{top}"], "g_b1_65536"
        else:
            want_tags = ["g_b1_1024", "g_b1_16384", "g_b1_65536", f"g_b1_{top}", f"g_c1_{top}", f"g_b2_{top}"]
            again = "g_b1_16384"
        out = [by_tag[t] for t in want_tags]
        G_META[f"{again}_r2"] = dict(G_META[again])
        out.append((f"{again}_r2", by_tag[again][1], by_tag[again][2]))
    elif G_ONLY_TAGS:
        bad = [t for t in G_ONLY_TAGS if t not in G_ALL_TAGS]
        if bad:
            sys.exit(f"BENCH_ONLY_TAGS names {', '.join(bad)}, not in this run's manifest list")
        if len(set(G_ONLY_TAGS)) != len(G_ONLY_TAGS):
            sys.exit("BENCH_ONLY_TAGS names a tag twice")
        out = [x for x in out if x[0] in G_ONLY_TAGS]
    return out


# Phase H's prompts (PREREGISTRATION.md, Phase H, "Prompts"; bench/H_HARNESS.md,
# item 5): bench/prompts/h_prompts.jsonl, whose sha256 must be the one the driver
# read from the registration, each line's system and user message sent as they
# are, in the file's order, under its tag.
H_PROMPT_FILE = "bench/prompts/h_prompts.jsonl"
# Phase S's run reads its own file under the same rules (bench/S_HARNESS.md); its load pilot reads Phase H's
S_PROMPT_FILE = "bench/prompts/s_prompts.jsonl"
V_PROMPT_FILE = "bench/prompts/v_prompts.jsonl"
W_PROMPT_FILE = "bench/prompts/w_prompts.jsonl"
PROMPT_FILE_REL = H_PROMPT_FILE                       # the file BENCH_PROMPTS=h100 read
H_FILE_SHA = ""
H_ALL_PROMPTS: list[tuple[str, str, str]] = []


def _h100() -> list[tuple[str, str, str]]:
    """The 100 requests of an arm-run in the file's order, or the tags
    BENCH_ONLY_TAGS names, in that order."""
    global H_FILE_SHA, PROMPT_FILE_REL
    if os.environ.get("BENCH_S_RUN", "").strip().lower() == "on" and not _env_bool("BENCH_LOAD_PILOT", False):
        PROMPT_FILE_REL = S_PROMPT_FILE
    if os.environ.get("BENCH_V_RUN", "").strip().lower() == "on" and not _env_bool("BENCH_LOAD_PILOT", False):
        PROMPT_FILE_REL = V_PROMPT_FILE
    if os.environ.get("BENCH_W_RUN", "").strip().lower() == "on" and not _env_bool("BENCH_LOAD_PILOT", False):
        PROMPT_FILE_REL = W_PROMPT_FILE
    path = Path(__file__).resolve().parent / "prompts" / Path(PROMPT_FILE_REL).name
    want = os.environ.get("BENCH_PROMPT_FILE_SHA", "").strip().lower()
    if not re.fullmatch(r"[0-9a-f]{64}", want):
        sys.exit(f"BENCH_PROMPTS=h100 needs BENCH_PROMPT_FILE_SHA, the registered sha256 of {PROMPT_FILE_REL}, "
                 f"as 64 hex digits")
    try:
        raw = path.read_bytes()
    except OSError as e:
        sys.exit(f"{PROMPT_FILE_REL} cannot be read: {e}")
    # hashlib here: this runs at import, before the helpers below are defined
    H_FILE_SHA = hashlib.sha256(raw).hexdigest()
    if H_FILE_SHA != want:
        sys.exit(f"{PROMPT_FILE_REL} has sha256 {H_FILE_SHA}, not the registered {want}")
    # split on b"\n" alone, as bench/h_prompts.py writes and reads it
    lines = raw.split(b"\n")
    if lines and lines[-1] == b"":
        lines.pop()
    out = []
    for i, ln in enumerate(lines, 1):
        try:
            rec = json.loads(ln)
            tag, system, user = rec["tag"], rec["system"], rec["user"]
        except (ValueError, KeyError, TypeError) as e:
            sys.exit(f"{PROMPT_FILE_REL} line {i} is not a prompt with tag, system and user: {e}")
        if not (isinstance(tag, str) and re.fullmatch(r"[a-z][a-z0-9_]*", tag)
                and isinstance(system, str) and isinstance(user, str)):
            sys.exit(f"{PROMPT_FILE_REL} line {i}: its tag, system or user is not as bench/h_prompts.py writes them")
        if tag in G_META:
            sys.exit(f"{PROMPT_FILE_REL} gives the tag {tag} twice")
        G_META[tag] = {"kind": rec.get("kind")}
        out.append((tag, system, user))
    G_ALL_TAGS[:] = [t for t, _, _ in out]
    # Phase K's settling sends the whole file in its order, whatever BENCH_ONLY_TAGS names
    H_ALL_PROMPTS[:] = out
    if G_PILOT_SET:
        sys.exit("BENCH_PILOT_SET is Phase G's list; a load pilot of BENCH_PROMPTS=h100 sends the first two prompts")
    if G_ONLY_TAGS:
        unknown = [t for t in G_ONLY_TAGS if t not in G_ALL_TAGS]
        if unknown:
            sys.exit(f"BENCH_ONLY_TAGS names {', '.join(unknown)}, not in {PROMPT_FILE_REL}")
        if len(set(G_ONLY_TAGS)) != len(G_ONLY_TAGS):
            sys.exit("BENCH_ONLY_TAGS names a tag twice")
        out = [x for x in out if x[0] in G_ONLY_TAGS]
    return out


def parse_all_limit(raw: str) -> dict[str, int]:
    """Phase H's BENCH_REQUEST_LIMITS, `all:SECONDS`: one positive whole number of
    seconds for every request."""
    m = re.fullmatch(r"\s*all:([1-9][0-9]*)\s*", raw)
    if not m:
        sys.exit(f"BENCH_REQUEST_LIMITS={raw!r}: BENCH_PROMPTS=h100 takes one limit for every request, all:SECONDS")
    return {"all": int(m.group(1))}


# Built only when chosen, so a runner copied without bench/prompts/ still runs
# the other sets.
PROMPT_SETS = {"v1": lambda: PROMPTS, "extended": lambda: PROMPTS_EXTENDED,
               "mtbench40": _mtbench40,
               "longctx": _longctx,
               "h100": _h100}
_PS = os.environ.get("BENCH_PROMPTS", "v1").strip().lower()
if _PS not in PROMPT_SETS:
    sys.exit(f"BENCH_PROMPTS must be one of {', '.join(PROMPT_SETS)}")
PROMPT_SET_NAME = _PS
PROMPTS = PROMPT_SETS[_PS]()

# Phase D's load pilot: each server configuration is started, warmed up and sent
# the first two prompts, to see that it loads, its peak GPU memory, its log's
# speculation-start and slot lines, and its time. It keeps nothing a decode
# rate could be derived from: the record holds only LOAD_PILOT_KEEP's fields,
# rows keep counts and how they ended, the arm-run's time is in whole minutes,
# nothing is printed with a rate, and the server log loses its timing lines and,
# from the first request on, its line stamps (scrub_pilot_log). Its directory is
# never an analysis input (analysis/d_report.py refuses it).
LOAD_PILOT = _env_bool("BENCH_LOAD_PILOT", False)
LOAD_PILOT_PROMPTS = 2
# Phase G's load pilot sends its own list (BENCH_PILOT_SET=g1), whole
if LOAD_PILOT and PROMPT_SET_NAME != "longctx":
    PROMPTS = PROMPTS[:LOAD_PILOT_PROMPTS]

# Phase G (bench/G_HARNESS.md, items 4, 5, 6, 10, 13 and 14).
# BENCH_RESUME=on: a crash ends the request it hit, not the arm-run; each arm-run
# is a loop over server instances (`run_arm_resume`).
RESUME = _env_bool("BENCH_RESUME", False)
# Per-level limits on a request, LEVEL:SECONDS; a request unanswered within its
# limit while its server is alive is a hang. Unset, every request has 900 s;
# under BENCH_LOAD_PILOT=on every request has 900 s whatever this says, and
# `within_limit` records whether it was answered within the limit it gives.
REQUEST_TIMEOUT_DEFAULT = 900
_LIMITS_RAW = os.environ.get("BENCH_REQUEST_LIMITS", "").strip()
REQUEST_LIMITS: dict[int, int] | None = None
if PROMPT_SET_NAME == "longctx":
    if _LIMITS_RAW:
        REQUEST_LIMITS = parse_request_limits(_LIMITS_RAW, [*(J_LEVELS_LOW if J_LONG else G_LOW_LEVELS), G_TOP[CTX]])
    for _m in G_META.values():
        _m["limit_s"] = REQUEST_LIMITS[_m["level"]] if REQUEST_LIMITS else REQUEST_TIMEOUT_DEFAULT
elif PROMPT_SET_NAME == "h100":
    # Phase H: one limit for every request (BENCH_PILOT_SET was refused with the prompts)
    if _LIMITS_RAW:
        REQUEST_LIMITS = parse_all_limit(_LIMITS_RAW)
    for _m in G_META.values():
        _m["limit_s"] = REQUEST_LIMITS["all"] if REQUEST_LIMITS else REQUEST_TIMEOUT_DEFAULT
else:
    for _name, _set in (("BENCH_REQUEST_LIMITS", _LIMITS_RAW), ("BENCH_PILOT_SET", G_PILOT_SET),
                        ("BENCH_ONLY_TAGS", G_ONLY_TAGS), ("BENCH_BLOCK", os.environ.get("BENCH_BLOCK", "").strip())):
        if _set:
            sys.exit(f"{_name} is Phase G's (BENCH_PROMPTS=longctx), not {PROMPT_SET_NAME}'s")
# the block a retry invocation fills (bench/run_d.sh's retry rounds), recorded
BLOCK = _env_int("BENCH_BLOCK", 0, 0) if os.environ.get("BENCH_BLOCK", "").strip() else None
# The driver's pid (bench/run_d.sh exports it once the offsets are zeroed). Before
# every request, warm-ups included, the runner checks that it is alive and stops
# if not, so a driver killed outright does not leave it running at 0 for hours.
DRIVER_PID_RAW = os.environ.get("BENCH_DRIVER_PID", "").strip()
if DRIVER_PID_RAW and not re.fullmatch(r"[1-9][0-9]*", DRIVER_PID_RAW):
    sys.exit(f"BENCH_DRIVER_PID={DRIVER_PID_RAW!r} is not a pid")
DRIVER_PID = int(DRIVER_PID_RAW) if DRIVER_PID_RAW else None
# Phase K (bench/K_HARNESS.md, item 7): the block's power limit, which turns the rest on. Each
# arm-run's energy window is two marks sent to bench/k_sampler.py (BENCH_K_SAMPLER, its directory),
# the first after the warm-up (and the settling) and before the first request, the second after
# the last response and before the server is told to stop; each request's send and receipt on
# CLOCK_MONOTONIC; the enforced limit read through bench/k_power.py before each server starts and
# after it stops, into BENCH_K_RUN's power.txt; and, with BENCH_K_SETTLE_FROM (CLOCK_MONOTONIC of
# the limit's change), the invocation's first arm-run settles the card first, by BENCH_K_SETTLE's
# rule, `C,SPAN,CAP,GAP,RESTARTS` (analysis/k2_predictions.py's numbers, which the driver passes). All of
# it goes to OUT/k/<arm>__rep<r>.json beside the arm-run's record, which it leaves as it was.
K_LIMIT = _env_int("BENCH_K_LIMIT", 0, 100, 450) if os.environ.get("BENCH_K_LIMIT", "").strip() else None
K_SAMPLER = os.environ.get("BENCH_K_SAMPLER", "").strip()
K_RUN = os.environ.get("BENCH_K_RUN", "").strip()
K_SETTLE_FROM_RAW = os.environ.get("BENCH_K_SETTLE_FROM", "").strip()
K_SETTLE_RAW = os.environ.get("BENCH_K_SETTLE", "").strip()
K_SETTLE_FROM: float | None = None
K_SETTLE: tuple[float, float, float, float, float] | None = None
if K_LIMIT is None:
    for _name in ("BENCH_K_SAMPLER", "BENCH_K_RUN", "BENCH_K_SETTLE_FROM", "BENCH_K_SETTLE"):
        if os.environ.get(_name, "").strip():
            sys.exit(f"{_name} is Phase K's: it needs BENCH_K_LIMIT")
else:
    if K_SETTLE_FROM_RAW:
        if not re.fullmatch(r"[0-9]+(\.[0-9]+)?", K_SETTLE_FROM_RAW):
            sys.exit(f"BENCH_K_SETTLE_FROM={K_SETTLE_FROM_RAW!r} is not a CLOCK_MONOTONIC time in seconds")
        K_SETTLE_FROM = float(K_SETTLE_FROM_RAW)
    if K_SETTLE_RAW:
        _m = re.fullmatch(r"([0-9]+(?:\.[0-9]+)?),([0-9]+),([0-9]+),([0-9]+(?:\.[0-9]+)?),([0-9])", K_SETTLE_RAW)
        if not _m or not 0 < float(_m.group(2)) <= float(_m.group(3)):
            sys.exit(f"BENCH_K_SETTLE={K_SETTLE_RAW!r} is not C,SPAN,CAP,GAP,RESTARTS with 0 < SPAN <= CAP")
        K_SETTLE = tuple(float(x) for x in _m.groups())
    if (K_SETTLE_FROM is None) != (K_SETTLE is None):
        sys.exit("BENCH_K_SETTLE_FROM and BENCH_K_SETTLE go together: the change's time and the rule")
K_SETTLE_PENDING = K_SETTLE_FROM is not None
K_MARKS_MOD = None
# how a crash's kernel log is read, after its server is stopped; {since} is the
# server's start, in Unix seconds
KERNEL_LOG_CMD = (os.environ.get("BENCH_KERNEL_LOG_CMD", "").strip()
                  or "sudo -n journalctl -k --no-pager -o short-iso --since @{since}")
# how long a crash's kernel log is read again while it shows no Xid line naming
# the server: a line the journal has not written yet would make a P crash an O
XID_WAIT_S = _env_int("BENCH_XID_WAIT_S", 10, 0, 60)
# Phase F's load pilot (PREREGISTRATION.md, Phase F, "Load pilot and positive
# control"): every arm's server also gets GGML_CUDA_GRAPH_DEBUG=1 and
# LLAMA_TRACE=1 and runs at -lv 5, where the CUDA graph lines are printed. Only
# a load pilot, only at that level, and that level only with it: a registered
# run logs at -lv 4 with neither variable.
GRAPH_DEBUG = _env_bool("BENCH_GRAPH_DEBUG", False)
GRAPH_DEBUG_ENV = {"GGML_CUDA_GRAPH_DEBUG": "1", "LLAMA_TRACE": "1"}
if GRAPH_DEBUG and not (LOAD_PILOT and _LV == "5"):
    sys.exit("BENCH_GRAPH_DEBUG=on is Phase F's load pilot: it needs BENCH_LOAD_PILOT=on and "
             "BENCH_LOG_VERBOSITY=5")
if _LV == "5" and not GRAPH_DEBUG:
    sys.exit("BENCH_LOG_VERBOSITY='5' is Phase F's load pilot's level only (BENCH_GRAPH_DEBUG=on); "
             "only 4 keeps the lines the runner reads and nothing more")
# Phase D: after an arm-run that crashed, this command runs before the next
# arm-run (the driver gives `bash bench/gpu_state.sh --expect`), and if it fails
# the run stops: the clock state every phase ran in is checked after any crash.
CRASH_GATE = shlex.split(os.environ.get("BENCH_CRASH_GATE", ""))

KV_FP16 = "--kv-fp16"
# The one common flag an arm's own flags may set: its value replaces the common
# one in place (`server_cmd`). Any other flag in both is refused (`arm_problems`).
PMIN_FLAG = "--spec-draft-p-min"
OVERRIDABLE = (PMIN_FLAG,)


def _draft(nmax, nmin=1, extra=(), p_min=None):
    args = (["-md", "{DRAFT}", "-ngld", "99", _NMAX, str(nmax), _NMIN, str(nmin)]
            + _SPEC_TYPE + BOS_OVERRIDE + list(extra))
    if p_min is not None:
        args += ["--spec-draft-p-min", str(p_min)]
    return args


def _ngram(kind, extra=()):
    if FLAVOR == "legacy":
        return ["--spec-type", kind] + list(extra)
    return ["--spec-type", kind] + list(extra)


def _mtp(nmax: int, nmin: int = 1) -> list[str]:
    """An MTP arm at draft length nmax, using the target's own MTP head."""
    return ["-md", "{MTP}", "-ngld", "99", _NMAX, str(nmax), _NMIN, str(nmin),
            "--spec-type", "draft-mtp"]


def _mtpe(nmax: int, nmin: int = 1) -> list[str]:
    """An MTP arm whose head is inside the target GGUF, as in Qwen4-35B-A3B.

    No `-md`: llama.cpp creates the draft context against the target itself.
    The spelling is master's whatever BENCH_FLAVOR says, because `draft-mtp` on
    an embedded head exists only on master, where `--draft-max` is removed.
    """
    return ["--spec-draft-n-max", str(nmax), "--spec-draft-n-min", str(nmin),
            "--spec-type", "draft-mtp"]


# Phase E: the truncated MTP arms' p_min, `--spec-draft-p-min 0.3` and `0.75`,
# by the name's suffix
E_PMIN = {"p30": "0.3", "p75": "0.75"}


def _mtpe_pmin(nmax: int, p_min: str) -> list[str]:
    """`_mtpe` with its own p_min (Phase E). The run's common flags carry
    `--spec-draft-p-min 0` (bench/run_d.sh); `server_cmd` puts this arm's value
    in that place, so the server gets the flag once, and the truncated arm's
    argv differs from the untruncated one's in that value alone."""
    return _mtpe(nmax) + [PMIN_FLAG, p_min]


def _draft_ext(nmax: int, nmin: int = 1) -> list[str]:
    """Phase D's external draft model: a separate GGUF under `draft-simple`.

    Not `_draft`, which adds BOS_OVERRIDE for the qwen3.6 drafter. At a274a3948
    `common_speculative_are_compatible` (common/speculative.cpp:108-171) compares
    the BOS id only when `add_bos` is set, and the EOS id only when `add_eos` is;
    both are false in Qwen4-35B-A3B's GGUF and in Qwen3.5-0.8B-Q8_0's, so
    neither id is compared and no override is needed. The rest holds for this
    pair: both vocabularies are gpt2, both hold 248320 tokens, and the text of
    every token from id 5 is identical. An incompatible pair throws in the
    `draft-simple` constructor at this build, with no translation fallback, and
    the server then runs without speculation (server-context.cpp:1528-1549).
    Master's spelling whatever BENCH_FLAVOR says, as for `_mtpe`.
    """
    return ["-md", "{DRAFT}", "-ngld", "99", "--spec-draft-n-max", str(nmax),
            "--spec-draft-n-min", str(nmin), "--spec-type", "draft-simple"]


def _dflash(nmax: int, nmin: int = 1) -> list[str]:
    """A DFlash arm at draft length nmax.

    No BOS override: that fix is specific to the Qwen3.5-0.8B matched-vocabulary
    drafter, which shipped without tokenizer.ggml.bos_token_id (ERRATA A2).
    DFlash reuses the target's own vocabulary, so the special-token gate in
    common_speculative_are_compatible() is not in play.
    """
    return ["-md", "{DFLASH}", "-ngld", "99", _NMAX, str(nmax), _NMIN, str(nmin),
            "--spec-type", "draft-dflash"]


ARMS: dict[str, list[str]] = {
    # --- P0-1: the decisive vocabulary A/B, kept for continuity ---------------
    "baseline":             [],
    # The same server as `baseline` under a second name, so a run can carry two
    # references and measure how far apart identical arms land.
    "baseline-b":           [],
    "draft-max8-translate": list(_DRAFT_ARGS),
    "draft-max8-matched":   list(_DRAFT_ARGS) + BOS_OVERRIDE,

    # --- P3-1: draft-length sweep, matched vocabulary, n_min pinned to 1 so the
    #           only thing varying is how many tokens the drafter may propose ---
    "spec-draft-n1":  _draft(1),
    "spec-draft-n2":  _draft(2),
    "spec-draft-n4":  _draft(4),
    "spec-draft-n8":  _draft(8),
    "spec-draft-n16": _draft(16),
    "spec-draft-n32": _draft(32),
    # Past MoESD's ~95-token expected-coverage threshold. A sweep that stops at
    # 32 cannot test that argument at all, so these three exist to reach the
    # regime it actually describes: if the amortisation MoESD predicts is real,
    # throughput should stop falling somewhere around here.
    "spec-draft-n64": _draft(64),
    "spec-draft-n96": _draft(96),
    "spec-draft-n128": _draft(128),

    # P2-2: DFlash against the SAME binary, which the archived v3 comparison
    # never had - it read a bcb5eeb64-vs-67cb0d507 difference as a DFlash
    # effect (ERRATA D4). Needs a drafter re-converted by post-merge master:
    # the archived GGUF lacks `target_layers` and the merged loader rejects it.
    # No BOS override here - that fix is specific to the Qwen3.5-0.8B drafter.
    # MTP: the target's own multi-token-prediction head, exported as a drafter.
    # This is the method the vLLM sibling result on this same hardware uses, so
    # until it runs here "llama.cpp loses where vLLM wins" confounds engine with
    # method. The drafter reuses the target's vocabulary, so no BOS override.
    "spec-mtp-n1":  _mtp(1),
    "spec-mtp-n2":  _mtp(2),
    "spec-mtp-n3":  _mtp(3),
    "spec-mtp-n4":  _mtp(4),
    "spec-mtp-n6":  _mtp(6),
    "spec-mtp-n8":  _mtp(8),
    "spec-mtpe-n1": _mtpe(1),
    "spec-mtpe-n2": _mtpe(2),
    "spec-mtpe-n3": _mtpe(3),
    "spec-mtpe-n4": _mtpe(4),
    "spec-mtpe-n5": _mtpe(5),
    # Phase D: depths 7 and 8, which verify 8 and 9 tokens and so sit either
    # side of the width where the expert matmuls leave MMVQ for MMQ, and the
    # external draft model at depth 4 (`_draft_ext`, MODEL_DRAFT). Depth 6 was
    # in a first draft of the design and is kept for its smoke test.
    "spec-mtpe-n6": _mtpe(6),
    "spec-mtpe-n7": _mtpe(7),
    "spec-mtpe-n8": _mtpe(8),
    "spec-ext-n4": _draft_ext(4),
    # Phase E: depths 2, 4 and 8 with drafts truncated at p_min 0.3 and 0.75
    **{f"spec-mtpe-n{_n}-{_t}": _mtpe_pmin(_n, _v) for _n in (2, 4, 8) for _t, _v in E_PMIN.items()},

    # Run J found n4 at +18.7 % aggregate and n8 already negative, so the
    # optimum is at or below 4 and the sweep has to reach down to 1 to bracket
    # it. A three-point sweep that happens to straddle the peak cannot say
    # where the peak is.
    "spec-dflash-n1":  _dflash(1),
    "spec-dflash-n2":  _dflash(2),
    "spec-dflash-n3":  _dflash(3),
    "spec-dflash-n4":  _dflash(4),
    "spec-dflash-n6":  _dflash(6),
    "spec-dflash-n8":  _dflash(8),
    "spec-dflash-n16": _dflash(16),

    # Plan S's third arm. Its server flags are its base's; what differs is the
    # server's ENVIRONMENT, which `ARM_ENV` below carries. It was first an entry
    # here with `--poll 0`, and that flag does nothing to the binary these runs
    # use: it is an OpenMP build (run Y's server log prints `OPENMP = 1`), and
    # in ggml-cpu.c at 3737e4137 the poll level is read only inside
    # `#ifndef GGML_USE_OPENMP`. OpenMP's own workers wait as libgomp says,
    # which `OMP_WAIT_POLICY` sets.
    "spec-dflash-n2-passive": _dflash(2),

    # p_min truncates a draft once the drafter's confidence drops below it. The
    # default CHANGED between the binaries this repository has used:
    #   9789512 / bcb5eeb64 -> 0.75   (every archived v1/v2/v3 number)
    #   master  3737e4137   -> 0.00   (the whole audit matrix, by default)
    # So the matrix ran with draft truncation OFF while every historical figure
    # ran with it on. These arms measure that difference instead of assuming it
    # away.
    "spec-draft-n8-pmin50":  _draft(8, p_min=0.50),
    "spec-draft-n8-pmin75":  _draft(8, p_min=0.75),
    "spec-draft-n8-pmin90":  _draft(8, p_min=0.90),
    "spec-draft-n32-pmin75": _draft(32, p_min=0.75),
    "spec-draft-n128-pmin75": _draft(128, p_min=0.75),
    # v1's actual classic-draft configuration, for comparability
    "spec-draft-v1cfg": _draft(8, 4),

    # --- the ngram family, which v1 could run and v2/v3 could not (ERRATA D6) --
    "ngram-cache":  _ngram("ngram-cache"),
    "ngram-simple": _ngram("ngram-simple"),
    # Successor mapping for v1's `--spec-type ngram-mod --spec-ngram-size-n 24
    # --draft-min 48 --draft-max 64`, checked against both trees:
    #   bcb5eeb64  ngram-mod read the GENERIC speculative.n_min / n_max and the
    #              shared speculative.ngram_size_n (whose help text mentioned
    #              only ngram-simple/ngram-map, but the ngram-mod draft loop
    #              used it as the lookup length)
    #   master     those knobs are split per implementation:
    #              ngram_mod.n_min / n_max / n_match
    # so 48/64/24 map to --spec-ngram-mod-n-{min,max,match} respectively.
    "ngram-mod-n24": _ngram("ngram-mod", ["--spec-ngram-mod-n-max", "64",
                                          "--spec-ngram-mod-n-min", "48",
                                          "--spec-ngram-mod-n-match", "24"]),

    # --- P1-2: the fp16-KV control the v1 matrix never had --------------------
    "baseline-kvfp16":    [KV_FP16],
    "ngram-cache-kvfp16": _ngram("ngram-cache") + [KV_FP16],

    # The two ngram-map variants master exposes and this repository had never
    # run. They need no draft model at all, so they are the cheapest available
    # test of whether "short drafts win" is a property of DFlash or a property
    # of draft volume. Their defaults are size_n 12 / size_m 48 / min_hits 1 -
    # a 48-token draft, which every other family here has been punished for.
    "ngram-map-k":        _ngram("ngram-map-k"),
    "ngram-map-k-m8":     _ngram("ngram-map-k", ["--spec-ngram-map-k-size-n", "12",
                                                 "--spec-ngram-map-k-size-m", "8"]),
    "ngram-map-k-m4":     _ngram("ngram-map-k", ["--spec-ngram-map-k-size-n", "12",
                                                 "--spec-ngram-map-k-size-m", "4"]),
    "ngram-map-k4v":      _ngram("ngram-map-k4v"),
    "ngram-map-k4v-m8":   _ngram("ngram-map-k4v", ["--spec-ngram-map-k4v-size-n", "12",
                                                   "--spec-ngram-map-k4v-size-m", "8"]),
    "ngram-map-k4v-m4":   _ngram("ngram-map-k4v", ["--spec-ngram-map-k4v-size-n", "12",
                                                   "--spec-ngram-map-k4v-size-m", "4"]),
}


# Per-arm server ENVIRONMENT, for the settings llama.cpp's runtime reads from
# the environment rather than from argv. One entry: plan S's third arm, where
# `OMP_WAIT_POLICY=passive` makes libgomp's idle workers sleep at once instead
# of spinning first (`GOMP_SPINCOUNT`, 300000 rounds when the policy is unset).
# It is per arm rather than per invocation for the reason the flags table is:
# the three arms of plan S have to share one invocation, because A16's step is
# between invocations. Keyed by BASE arm, like the flags, so the pin and
# hard-cap suffixes carry it.
ARM_ENV: dict[str, dict[str, str]] = {
    "spec-dflash-n2-passive": {"OMP_WAIT_POLICY": "passive"},
}
# Phase F (PREREGISTRATION.md, Phase F, "Arms"): four arms with the CUDA graphs
# off, `GGML_CUDA_DISABLE_GRAPHS=1` (any value turns them off,
# ggml/src/ggml-cuda/graph.cuh:66), and two with llama's graph reuse off,
# `LLAMA_GRAPH_REUSE_DISABLE=1` (src/llama-context.cpp:377-383). Each runs its
# base arm's flags; its server's environment is what differs.
F_GRAPHS_OFF = {"GGML_CUDA_DISABLE_GRAPHS": "1"}
F_REUSE_OFF = {"LLAMA_GRAPH_REUSE_DISABLE": "1"}
F_ARMS_G0 = ("baseline", "spec-mtpe-n1", "spec-mtpe-n2", "spec-mtpe-n2-p30")
F_ARMS_R0 = ("spec-mtpe-n2", "spec-mtpe-n2-p30")
for _a in F_ARMS_G0:
    ARMS[f"{_a}-g0"] = list(ARMS[_a])
    ARM_ENV[f"{_a}-g0"] = dict(F_GRAPHS_OFF)
for _a in F_ARMS_R0:
    ARMS[f"{_a}-r0"] = list(ARMS[_a])
    ARM_ENV[f"{_a}-r0"] = dict(F_REUSE_OFF)
# llama.cpp's and ggml's own variables an arm may set, each by its exact name:
# a prefix such as LLAMA_ would also admit LLAMA_SERVER_BIN, the runner's own
ARM_ENV_NAMES = ("GGML_CUDA_DISABLE_GRAPHS", "LLAMA_GRAPH_REUSE_DISABLE")
# Phase F's variables and its pilot's two. From the invocation's environment
# any of them would reach every arm's server, a graphs-on arm's among them, so
# the runner refuses them there, and `start_server` gives a server only those
# its arm sets.
GRAPH_ENV_NAMES = ARM_ENV_NAMES + tuple(GRAPH_DEBUG_ENV)
# The runtime's variables, by prefix: libgomp's `OMP_` and `GOMP_`, and the
# `KMP_` spelling LLVM's and Intel's runtimes read, which ggml itself sets when
# it is absent. One of these in the INVOCATION's environment would reach every
# arm and be recorded nowhere, so it is refused below; an arm that needs one
# says so in `ARM_ENV`, and every arm-run records what its server was given.
# `OMP_NUM_THREADS` alone is let through: `bench/host_guard.py` sets it in every
# verification process and its children, ggml passes `num_threads` explicitly so
# it does not size the team, and the arm-run records it like the rest.
RUNTIME_ENV_PREFIXES = ("OMP_", "GOMP_", "KMP_")
_inherited_runtime_env = sorted(k for k in os.environ
                                if k.startswith(RUNTIME_ENV_PREFIXES)
                                and k != "OMP_NUM_THREADS")
if _inherited_runtime_env:
    sys.exit(f"{', '.join(_inherited_runtime_env)} set in the environment this "
             f"runner was started with. Every arm's server would inherit "
             f"{'them' if len(_inherited_runtime_env) > 1 else 'it'} and no record "
             f"would say so; unset {'them' if len(_inherited_runtime_env) > 1 else 'it'}, "
             f"and put a per-arm setting in ARM_ENV.")
_inherited_graph_env = sorted(k for k in GRAPH_ENV_NAMES if k in os.environ)
if _inherited_graph_env:
    sys.exit(f"{', '.join(_inherited_graph_env)} set in the environment this runner was "
             f"started with. Every arm's server would inherit it, the arms meant to run "
             f"without it among them; unset it, and put a per-arm setting in ARM_ENV.")
for _a, _e in ARM_ENV.items():
    if _a not in ARMS:
        sys.exit(f"ARM_ENV names {_a!r}, which is not an arm")
    if any(not (k.startswith(RUNTIME_ENV_PREFIXES) or k in ARM_ENV_NAMES) for k in _e):
        sys.exit(f"ARM_ENV[{_a!r}] sets {sorted(_e)}, and only the OpenMP "
                 f"runtime's variables and {', '.join(ARM_ENV_NAMES)} belong there")


def arm_env_of(arm: str) -> dict[str, str]:
    """The environment this arm's server gets beyond the runner's own: its
    `ARM_ENV`, in Phase F's load pilot the two debug variables, and in Phase Q's
    load pilot LLAMA_TRACE=1, so that its `accepted x/y draft tokens` lines are
    logged (never in a run, whose timings it would cost)."""
    if Q_RUN and LOAD_PILOT:
        return {**ARM_ENV.get(arm_base(arm), {}), TRACE_ENV: "1"}
    return {**ARM_ENV.get(arm_base(arm), {}), **(GRAPH_DEBUG_ENV if GRAPH_DEBUG else {})}


# Concurrency as a property of the arm (Phase D, D3): `<base>-c<N>` runs its
# server with `--parallel N -cb` and `-c` of N times BENCH_CTX, so every slot
# keeps BENCH_CTX, and its client keeps N requests in flight. An arm without it
# runs at BENCH_CONCURRENCY, which must then be 1, on one slot (BENCH_PIN_SLOTS),
# so that both levels share one invocation and one balanced square.
#
# The three suffixes compose in one order, `<base>[HARDCAP][-c<N>][PIN]`, and
# are resolved from the outside in. At each step a real arm wins: a table entry
# whose name happens to end like a suffix is served as itself. Anything that
# does not resolve to a table entry is refused before the first server starts.
CONC_MAX = 16
for _n, _s in (("BENCH_HARDCAP_SUFFIX", HARDCAP_SUFFIX), ("BENCH_PIN_SUFFIX", PIN_SUFFIX)):
    if _s and re.search(r"-c[0-9]+$", _s):
        sys.exit(f"{_n}={_s!r} ends like the concurrency suffix -c<N>, so an arm "
                 f"name would read two ways")
if HARDCAP_SUFFIX and PIN_SUFFIX and (HARDCAP_SUFFIX.endswith(PIN_SUFFIX)
                                      or PIN_SUFFIX.endswith(HARDCAP_SUFFIX)):
    sys.exit(f"BENCH_HARDCAP_SUFFIX={HARDCAP_SUFFIX!r} and BENCH_PIN_SUFFIX="
             f"{PIN_SUFFIX!r}: one ends with the other, so an arm name would read two ways")
# Phase H (bench/H_HARNESS.md, item 2): a second llama-server. An arm whose name
# ends with BENCH_BIN_SUFFIX runs on BENCH_ALT_SERVER_BIN with its base arm's
# flags, every other arm on LLAMA_SERVER_BIN, so the two builds share one
# invocation and one balanced square. The suffix is the outermost of the four,
# `<base>[HARDCAP][-c<N>][PIN][BIN]`, resolved first. A `BENCH_*` name, because
# bench/run_d.sh passes the runner only those; Phase H's alone (BENCH_PROMPTS=h100,
# below), where bench/h_builds.py says what each binary must be.
ALT_SERVER = os.environ.get("BENCH_ALT_SERVER_BIN", "").strip()
BIN_SUFFIX = os.environ.get("BENCH_BIN_SUFFIX", "").strip()
if bool(ALT_SERVER) != bool(BIN_SUFFIX):
    sys.exit("BENCH_ALT_SERVER_BIN and BENCH_BIN_SUFFIX go together: one names the second binary, "
             "the other the arms that run on it")
if BIN_SUFFIX:
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", BIN_SUFFIX) or BIN_SUFFIX in (".", ".."):
        sys.exit(f"BENCH_BIN_SUFFIX={BIN_SUFFIX!r} is not a name an arm may have; it becomes part of a "
                 f"treatment identity and of a filename")
    if re.search(r"-c[0-9]+$", BIN_SUFFIX):
        sys.exit(f"BENCH_BIN_SUFFIX={BIN_SUFFIX!r} ends like the concurrency suffix -c<N>, so an arm "
                 f"name would read two ways")
    for _n, _s in (("BENCH_HARDCAP_SUFFIX", HARDCAP_SUFFIX), ("BENCH_PIN_SUFFIX", PIN_SUFFIX)):
        if _s and (_s.endswith(BIN_SUFFIX) or BIN_SUFFIX.endswith(_s)):
            sys.exit(f"{_n}={_s!r} and BENCH_BIN_SUFFIX={BIN_SUFFIX!r}: one ends with the other, so an "
                     f"arm name would read two ways")
# Phase I (bench/I_HARNESS.md, items 2 to 8): BENCH_STREAM=on streams every request
# (`chat_stream`, read by bench/i_stream.py) but those of an arm whose name ends with
# BENCH_NOSTREAM_SUFFIX, which runs its name's server, same argv, with its requests
# not streamed. The suffix is the outermost of the five,
# `<base>[HARDCAP][-c<N>][PIN][BIN][NOSTREAM]`, resolved first. Phase I's alone
# (BENCH_PROMPTS=h100; `i_problems` holds the rest of its settings).
STREAM = _env_bool("BENCH_STREAM", False)
NOSTREAM_SUFFIX = os.environ.get("BENCH_NOSTREAM_SUFFIX", "").strip()
# how long a stream that broke waits for its server to exit before it is read as
# a stream broken on a live server (`stream_server_gone`)
STREAM_EXIT_WAIT_S = _env_int("BENCH_STREAM_EXIT_WAIT_S", 5, 0, 60)
# Phase J streams Phase G's long prompts (J_LONG, above)
if STREAM and PROMPT_SET_NAME not in ("h100", "longctx"):
    sys.exit(f"BENCH_STREAM=on is Phase I's (BENCH_PROMPTS=h100) and Phase J's (longctx), not {PROMPT_SET_NAME}'s")
if NOSTREAM_SUFFIX:
    if not STREAM:
        sys.exit("BENCH_NOSTREAM_SUFFIX names the arms whose requests are not streamed: it needs BENCH_STREAM=on")
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", NOSTREAM_SUFFIX) or NOSTREAM_SUFFIX in (".", ".."):
        sys.exit(f"BENCH_NOSTREAM_SUFFIX={NOSTREAM_SUFFIX!r} is not a name an arm may have; it becomes part of a "
                 f"treatment identity and of a filename")
    if re.search(r"-c[0-9]+$", NOSTREAM_SUFFIX):
        sys.exit(f"BENCH_NOSTREAM_SUFFIX={NOSTREAM_SUFFIX!r} ends like the concurrency suffix -c<N>, so an arm "
                 f"name would read two ways")
    for _n, _s in (("BENCH_HARDCAP_SUFFIX", HARDCAP_SUFFIX), ("BENCH_PIN_SUFFIX", PIN_SUFFIX),
                   ("BENCH_BIN_SUFFIX", BIN_SUFFIX)):
        if _s and (_s.endswith(NOSTREAM_SUFFIX) or NOSTREAM_SUFFIX.endswith(_s)):
            sys.exit(f"{_n}={_s!r} and BENCH_NOSTREAM_SUFFIX={NOSTREAM_SUFFIX!r}: one ends with the other, so an "
                     f"arm name would read two ways")
I_STREAM = None
if STREAM:
    _is_spec = importlib.util.spec_from_file_location("i_stream", Path(__file__).resolve().parent / "i_stream.py")
    I_STREAM = importlib.util.module_from_spec(_is_spec)
    _is_spec.loader.exec_module(I_STREAM)


# Phase M (bench/M_HARNESS.md, item 3): a second model file. An arm whose name ends
# with BENCH_MODEL_SUFFIX loads BENCH_ALT_MODEL (`-m`), every other arm MODEL_TARGET,
# with the same argv otherwise, so the two files share one invocation and one
# balanced square. Phase M's and Phase I's revision's alone (BENCH_PROMPTS=h100;
# `m_problems` holds the rest, `i_problems` Phase I's). Phase I's revision streams
# (bench/I_HARNESS.md, R2): its -nostream is the outermost of the six suffixes,
# `<base>[HARDCAP][-c<N>][PIN][BIN][MODEL][NOSTREAM]`, resolved first, and the model
# suffix next; without streaming the model suffix is the outermost.
ALT_MODEL = os.environ.get("BENCH_ALT_MODEL", "").strip()
MODEL_SUFFIX = os.environ.get("BENCH_MODEL_SUFFIX", "").strip()
if bool(ALT_MODEL) != bool(MODEL_SUFFIX):
    sys.exit("BENCH_ALT_MODEL and BENCH_MODEL_SUFFIX go together: one names the second model file, "
             "the other the arms that load it")
if MODEL_SUFFIX:
    if PROMPT_SET_NAME != "h100" and not J_LONG:
        sys.exit(f"BENCH_MODEL_SUFFIX is Phase M's and Phase I's (BENCH_PROMPTS=h100) and Phase J's (longctx, "
                 f"streamed), not {PROMPT_SET_NAME}'s")
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", MODEL_SUFFIX) or MODEL_SUFFIX in (".", ".."):
        sys.exit(f"BENCH_MODEL_SUFFIX={MODEL_SUFFIX!r} is not a name an arm may have; it becomes part of a "
                 f"treatment identity and of a filename")
    if re.search(r"-c[0-9]+$", MODEL_SUFFIX):
        sys.exit(f"BENCH_MODEL_SUFFIX={MODEL_SUFFIX!r} ends like the concurrency suffix -c<N>, so an arm "
                 f"name would read two ways")
    for _n, _s in (("BENCH_HARDCAP_SUFFIX", HARDCAP_SUFFIX), ("BENCH_PIN_SUFFIX", PIN_SUFFIX),
                   ("BENCH_BIN_SUFFIX", BIN_SUFFIX), ("BENCH_NOSTREAM_SUFFIX", NOSTREAM_SUFFIX)):
        if _s and (_s.endswith(MODEL_SUFFIX) or MODEL_SUFFIX.endswith(_s)):
            sys.exit(f"{_n}={_s!r} and BENCH_MODEL_SUFFIX={MODEL_SUFFIX!r}: one ends with the other, so an "
                     f"arm name would read two ways")


# Phase N (bench/N_HARNESS.md, item 2): a second model family in the run. An arm whose
# name ends with BENCH_MODEL2_SUFFIX loads BENCH_ALT_MODEL2 (`-m`) and runs its
# counterpart's argv without BENCH_MODEL2_DROP's flag and value, the placement of a tensor
# the second model does not have; nothing else differs. With BENCH_N_BUILD=on every arm
# runs on the one build bench/n_builds.py's record names, and each server's log must name
# its arm's file's architecture (BENCH_MODEL_ARCH, BENCH_MODEL2_ARCH).
N_BUILD = os.environ.get("BENCH_N_BUILD", "").strip().lower()
if N_BUILD not in ("", "on", "off"):
    sys.exit(f"BENCH_N_BUILD={N_BUILD!r} is not on or off")
N_BUILD = N_BUILD == "on"
D2T_LOG = os.environ.get("BENCH_D2T_LOG", "")
if D2T_LOG and not N_BUILD:
    sys.exit("BENCH_D2T_LOG is Phase N's: it needs BENCH_N_BUILD=on")
ALT_MODEL2 = os.environ.get("BENCH_ALT_MODEL2", "").strip()
MODEL2_SUFFIX = os.environ.get("BENCH_MODEL2_SUFFIX", "").strip()
MODEL2_DROP = shlex.split(os.environ.get("BENCH_MODEL2_DROP", ""))
MODEL_ARCH = os.environ.get("BENCH_MODEL_ARCH", "").strip()
MODEL2_ARCH = os.environ.get("BENCH_MODEL2_ARCH", "").strip()
if bool(ALT_MODEL2) != bool(MODEL2_SUFFIX):
    sys.exit("BENCH_ALT_MODEL2 and BENCH_MODEL2_SUFFIX go together: one names the second model's file, "
             "the other the arms that load it")
if MODEL2_SUFFIX:
    if not (N_BUILD and MODEL_SUFFIX):
        sys.exit("BENCH_MODEL2_SUFFIX is Phase N's: it needs BENCH_N_BUILD=on and BENCH_MODEL_SUFFIX")
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", MODEL2_SUFFIX) or MODEL2_SUFFIX in (".", ".."):
        sys.exit(f"BENCH_MODEL2_SUFFIX={MODEL2_SUFFIX!r} is not a name an arm may have")
    if re.search(r"-c[0-9]+$", MODEL2_SUFFIX):
        sys.exit(f"BENCH_MODEL2_SUFFIX={MODEL2_SUFFIX!r} ends like the concurrency suffix -c<N>, so an arm "
                 f"name would read two ways")
    for _n, _s in (("BENCH_HARDCAP_SUFFIX", HARDCAP_SUFFIX), ("BENCH_PIN_SUFFIX", PIN_SUFFIX),
                   ("BENCH_BIN_SUFFIX", BIN_SUFFIX), ("BENCH_NOSTREAM_SUFFIX", NOSTREAM_SUFFIX),
                   ("BENCH_MODEL_SUFFIX", MODEL_SUFFIX)):
        if _s and (_s.endswith(MODEL2_SUFFIX) or MODEL2_SUFFIX.endswith(_s)):
            sys.exit(f"{_n}={_s!r} and BENCH_MODEL2_SUFFIX={MODEL2_SUFFIX!r}: one ends with the other, so an "
                     f"arm name would read two ways")
    if len(MODEL2_DROP) != 2 or not MODEL2_DROP[0].startswith("-"):
        sys.exit(f"BENCH_MODEL2_DROP={' '.join(MODEL2_DROP)!r} is not one flag and its value")
    if not (MODEL_ARCH and MODEL2_ARCH):
        sys.exit("BENCH_MODEL2_SUFFIX needs BENCH_MODEL_ARCH and BENCH_MODEL2_ARCH, each file's architecture")
elif MODEL2_DROP or MODEL2_ARCH or MODEL_ARCH:
    sys.exit("BENCH_MODEL2_DROP, BENCH_MODEL_ARCH and BENCH_MODEL2_ARCH are Phase N's: they need "
             "BENCH_MODEL2_SUFFIX")
# Phase P (bench/P_HARNESS.md, item 2): Phase N's build and Qwen4 file alone, a thinking state per arm and
# requests in flight. An arm's name is Phase N's Qwen4 arm with at most one Phase P suffix, the outermost
# of all: `-think0` (thinking off, one request in flight) or `-c<N>` (N requests in flight, thinking on).
P_RUN = os.environ.get("BENCH_P_RUN", "").strip().lower()
if P_RUN not in ("", "on", "off"):
    sys.exit(f"BENCH_P_RUN={P_RUN!r} is not on or off")
P_RUN = P_RUN == "on"
P_THINK0 = "-think0"
if P_RUN and not N_BUILD:
    sys.exit("BENCH_P_RUN=on is Phase P's, on Phase N's build: it needs BENCH_N_BUILD=on")
if P_RUN and MODEL2_SUFFIX:
    sys.exit("BENCH_P_RUN=on runs Qwen4's file alone: BENCH_MODEL2_SUFFIX and BENCH_ALT_MODEL2 are Phase N's")
# Phase R (bench/R_HARNESS.md): Phase P's harness with a second model file, the old one as MODEL_TARGET and
# the new one as BENCH_ALT_MODEL, which the -mtp1207 arms load, and the registered schedule of sub-blocks.
# Its arms, schedule and collapse detector are analysis/r_predictions.py's.
R_RUN = os.environ.get("BENCH_R_RUN", "").strip().lower()
if R_RUN not in ("", "on", "off"):
    sys.exit(f"BENCH_R_RUN={R_RUN!r} is not on or off")
R_RUN = R_RUN == "on"
if R_RUN and not P_RUN:
    sys.exit("BENCH_R_RUN=on is Phase R's, on Phase P's harness: it needs BENCH_P_RUN=on")
# Phase S (bench/S_HARNESS.md): Phase P's harness with the new file alone, sixteen arms, the registered
# schedule of sub-blocks and, in the run, its own prompt file. Its arms and schedule are
# analysis/s_predictions.py's; its crash, collapse and file rules are Phase R's.
S_RUN = os.environ.get("BENCH_S_RUN", "").strip().lower()
if S_RUN not in ("", "on", "off"):
    sys.exit(f"BENCH_S_RUN={S_RUN!r} is not on or off")
S_RUN = S_RUN == "on"
if S_RUN and not P_RUN:
    sys.exit("BENCH_S_RUN=on is Phase S's, on Phase P's harness: it needs BENCH_P_RUN=on")
if S_RUN and R_RUN:
    sys.exit("BENCH_S_RUN=on and BENCH_R_RUN=on are two phases' runs: set one")
# Phase T (analysis/t_predictions.py): Phase S's one-request arms on the second host, with that host's build
# record and its own sub-blocks, and no VRAM temperature, which needs root
T_RUN = os.environ.get("BENCH_T_RUN", "").strip().lower()
if T_RUN not in ("", "on", "off"):
    sys.exit(f"BENCH_T_RUN={T_RUN!r} is not on or off")
T_RUN = T_RUN == "on"
if T_RUN and not S_RUN:
    sys.exit("BENCH_T_RUN=on is Phase T's, on Phase S's harness: it needs BENCH_S_RUN=on")
_T_PRED = None


def _t_predictions():
    """analysis/t_predictions.py, Phase T's arms, sub-blocks and second host, loaded by its path once when first
    needed: the file beside this runner, whatever else is imported under its name."""
    global _T_PRED
    if _T_PRED is None:
        spec = importlib.util.spec_from_file_location(
            "t_predictions_of_runner", Path(__file__).resolve().parents[1] / "analysis" / "t_predictions.py")
        _T_PRED = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_T_PRED)
    return _T_PRED


# Phase V (analysis/v_predictions.py): Phase S's harness with twenty arms, each with two or four requests in
# flight, thinking on and off, the control under two names of its own, and its own prompt file
V_RUN = os.environ.get("BENCH_V_RUN", "").strip().lower()
if V_RUN not in ("", "on", "off"):
    sys.exit(f"BENCH_V_RUN={V_RUN!r} is not on or off")
V_RUN = V_RUN == "on"
if V_RUN and not S_RUN:
    sys.exit("BENCH_V_RUN=on is Phase V's, on Phase S's harness: it needs BENCH_S_RUN=on")
if V_RUN and T_RUN:
    sys.exit("BENCH_V_RUN=on and BENCH_T_RUN=on are two phases' runs: set one")
_V_PRED = None


def _v_predictions():
    """analysis/v_predictions.py, loaded by its path once when first needed, as Phase T's is."""
    global _V_PRED
    if _V_PRED is None:
        spec = importlib.util.spec_from_file_location(
            "v_predictions_of_runner", Path(__file__).resolve().parents[1] / "analysis" / "v_predictions.py")
        _V_PRED = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_V_PRED)
    return _V_PRED


# Phase W (analysis/w_predictions.py): seven arms on the second host with both clocks locked, one block an
# invocation, on Phase P's harness with Phase S's collapse detector and its own prompt file
W_RUN = os.environ.get("BENCH_W_RUN", "").strip().lower()
if W_RUN not in ("", "on", "off"):
    sys.exit(f"BENCH_W_RUN={W_RUN!r} is not on or off")
W_RUN = W_RUN == "on"
if W_RUN and not P_RUN:
    sys.exit("BENCH_W_RUN=on is Phase W's, on Phase P's harness: it needs BENCH_P_RUN=on")
if W_RUN and (R_RUN or S_RUN or T_RUN):
    sys.exit("BENCH_W_RUN=on is its own phase: set none of BENCH_R_RUN, BENCH_S_RUN and BENCH_T_RUN")
_W_PRED = None


def _w_predictions():
    """analysis/w_predictions.py, loaded by its path once when first needed, as Phase T's is."""
    global _W_PRED
    if _W_PRED is None:
        spec = importlib.util.spec_from_file_location(
            "w_predictions_of_runner", Path(__file__).resolve().parents[1] / "analysis" / "w_predictions.py")
        _W_PRED = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_W_PRED)
    return _W_PRED


def _second_host():
    """The module of the phase that runs on the second host, Phase T or W, or None."""
    return _t_predictions() if T_RUN else _w_predictions() if W_RUN else None
# Phase Q (bench/Q_HARNESS.md, item 2): Phase N's build, argv and Qwen4 file, one request at a time with
# resume, at each arm's own sampling: an arm's name is Phase N's Qwen4 arm with Phase Q's suffixes, outermost
# first `-prob` (probabilistic drafts), `-s<N>` (the seed) and `-t1` (the file's default sampling), read by
# bench/q_plan.py's `arm_spec`, never here. BENCH_Q_ROUND is the run's round: 0 for the square, 1 and 2 for
# the retry rounds, whose requests do not enter KN1.
Q_RUN = os.environ.get("BENCH_Q_RUN", "").strip().lower()
if Q_RUN not in ("", "on", "off"):
    sys.exit(f"BENCH_Q_RUN={Q_RUN!r} is not on or off")
Q_RUN = Q_RUN == "on"
_Q_ROUND = os.environ.get("BENCH_Q_ROUND", "").strip()
if _Q_ROUND and not Q_RUN:
    sys.exit("BENCH_Q_ROUND is Phase Q's: it needs BENCH_Q_RUN=on")
if _Q_ROUND not in ("", "0", "1", "2"):
    sys.exit(f"BENCH_Q_ROUND={_Q_ROUND!r} is not 0, 1 or 2")
Q_ROUND = int(_Q_ROUND or "0")
# Phase Q's design, by analysis/q_predictions.py's cascade: the eight arms in an 8 x 8 Williams square, the same
# square's first six rows (8x6, balance lost, as the cascade states), or the six arms of the fallback in their own
# 6 x 6 square; the driver passes it, and the runner holds BENCH_ARMS and BENCH_REPEATS to it
Q_DESIGN = os.environ.get("BENCH_Q_DESIGN", "").strip()
if Q_DESIGN and not Q_RUN:
    sys.exit("BENCH_Q_DESIGN is Phase Q's: it needs BENCH_Q_RUN=on")
if Q_DESIGN not in ("", "8x8", "8x6", "6x6"):
    sys.exit(f"BENCH_Q_DESIGN={Q_DESIGN!r} is not 8x8, 8x6 or 6x6")
if Q_RUN and not N_BUILD:
    sys.exit("BENCH_Q_RUN=on is Phase Q's, on Phase N's build: it needs BENCH_N_BUILD=on")
if Q_RUN and P_RUN:
    sys.exit("BENCH_Q_RUN=on and BENCH_P_RUN=on are two phases' runs: set one")
if Q_RUN and MODEL2_SUFFIX:
    sys.exit("BENCH_Q_RUN=on runs Qwen4's file alone: BENCH_MODEL2_SUFFIX and BENCH_ALT_MODEL2 are Phase N's")
if N_BUILD and not MODEL2_SUFFIX and not P_RUN and not Q_RUN:
    sys.exit("BENCH_N_BUILD=on is Phase N's: it needs BENCH_MODEL2_SUFFIX and BENCH_ALT_MODEL2")
TRACE_ENV = "LLAMA_TRACE"


def parse_arm(arm: str) -> dict | None:
    """Under BENCH_P_RUN=on, Phase P's suffix first (`p_parse_arm`); under BENCH_Q_RUN=on Phase Q's
    (`q_parse_arm`); else `parse_stream_arm`."""
    if Q_RUN:
        return q_parse_arm(arm)
    return p_parse_arm(arm) if P_RUN else parse_stream_arm(arm)


_Q_PLAN = None


def _q_plan():
    """bench/q_plan.py, imported once when first needed: what a Phase Q arm's name means."""
    global _Q_PLAN
    if _Q_PLAN is None:
        _spec = importlib.util.spec_from_file_location("q_plan_for_runner", Path(__file__).resolve().parent / "q_plan.py")
        _Q_PLAN = importlib.util.module_from_spec(_spec)
        _spec.loader.exec_module(_Q_PLAN)
    return _Q_PLAN


def q_parse_arm(arm: str) -> dict | None:
    """Phase Q: `parse_stream_arm` of Phase N's Qwen4 arm the name carries (bench/q_plan.py's `arm_spec`
    strips Phase Q's suffixes and holds the rest to Phase N's Qwen4 arm exactly), with `sampling` ("t1" or
    "t0"), `seed` and `draft_sampling`; None for a name `arm_spec` refuses."""
    try:
        q = _q_plan().arm_spec(arm)
    except ValueError:
        return None
    p = parse_stream_arm(q["n_arm"])
    if p is None:
        return None
    return {**p, "sampling": q["sampling"], "seed": q["seed"], "draft_sampling": q["draft_sampling"]}


def q_sampling(arm: str) -> dict:
    """Phase Q: the sampling fields every request of the arm sends, its warm-up's included."""
    return _q_plan().body_fields(arm)


def arm_draft_sampling(arm: str) -> str | None:
    """Phase Q: "probabilistic" for a `-prob` arm, whose server runs `--spec-draft-sampling probabilistic`;
    None for every other arm and outside Phase Q (the common argv's value stands)."""
    if not Q_RUN:
        return None
    p = parse_arm(arm)
    return "probabilistic" if p and p.get("draft_sampling") == "probabilistic" else None


def q_kn1(attempt: int, instance: int, after_broken: bool = False) -> tuple[bool, str | None]:
    """KN1's exclusion rule (bench/Q_HARNESS.md, item 2): a request does not enter KN1 when it is a retry
    round's, a second attempt, or on any server after its arm-run's first, every later request of that
    arm-run included, since each crash starts the next server; nor when a request before it in its arm-run was
    a stream broken on a live server (`after_broken`), every later one too: the state it cut short carries on
    (llama.cpp #34210)."""
    if Q_ROUND:
        return True, f"retry round {Q_ROUND}"
    if attempt > 1:
        return True, f"attempt {attempt}"
    if instance > 1:
        return True, f"server instance {instance}, after a crash"
    if after_broken:
        return True, "a request before it in its arm-run was a broken stream"
    return False, None


def q_after_broken(rows: list[dict]) -> bool:
    """Phase Q: whether a request already answered in this arm-run was a stream broken on a live server; every
    later request of the arm-run follows its cut-short state (llama.cpp #34210) and is out of KN1."""
    return any(r.get("streamed") and not (r.get("stream") or {}).get("answered") for r in rows)


def p_parse_arm(arm: str) -> dict | None:
    """Phase P: `parse_stream_arm` of the name without its Phase P suffix, with `think` (False for a
    `-think0` name) and `concurrency` (the N of a `-c<N>` suffix, 2 to CONC_MAX, else None). The inner
    name may carry no `-c<N>` of its own: a level is Phase P's suffix alone. Under BENCH_V_RUN=on,
    `v_parse_arm`."""
    if V_RUN:
        return v_parse_arm(arm)
    name, think, conc = arm, True, None
    if name.endswith(P_THINK0) and len(name) > len(P_THINK0):
        name, think = name[:-len(P_THINK0)], False
    else:
        m = re.fullmatch(r"(.+)-c([0-9]+)", name)
        if m:
            if not (re.fullmatch(r"[1-9][0-9]*", m.group(2)) and 2 <= int(m.group(2)) <= CONC_MAX):
                return None
            name, conc = m.group(1), int(m.group(2))
    p = parse_stream_arm(name)
    if p is None or p.get("concurrency"):
        return None
    return {**p, "concurrency": conc, "think": think}


def v_parse_arm(arm: str) -> dict | None:
    """Phase V: `parse_stream_arm` of the name without its suffixes, outermost first `-c2` or `-c4`, `-think0`
    and the control's `-aa1` or `-aa2`, with `concurrency` and `think`; None without a level of its own. An
    `-aa` name is the arm of the same name without it: the same file, argv and request bodies."""
    m = re.fullmatch(r"(.+?)(?:-aa[12])?(-think0)?-c([24])", arm)
    if not m:
        return None
    p = parse_stream_arm(m.group(1))
    if p is None or p.get("concurrency"):
        return None
    return {**p, "concurrency": int(m.group(3)), "think": m.group(2) is None}


def arm_thinks(arm: str) -> bool:
    """Phase P: False for a `-think0` arm; True for every other arm and outside Phase P."""
    p = parse_arm(arm)
    return not (P_RUN and p is not None and p.get("think") is False)


def parse_stream_arm(arm: str) -> dict | None:
    """`parse_model_arm`, and under BENCH_STREAM=on `streamed`: false for an arm
    whose name ends with BENCH_NOSTREAM_SUFFIX, resolved first, a real arm
    winning as at every step. Without BENCH_STREAM the dict is as it was, so a
    manifest's `arm_names` is unchanged for every run before Phase I."""
    if NOSTREAM_SUFFIX and arm not in ARMS and arm.endswith(NOSTREAM_SUFFIX) and len(arm) > len(NOSTREAM_SUFFIX):
        p = parse_model_arm(arm[:-len(NOSTREAM_SUFFIX)])
        return None if p is None else {**p, "streamed": False}
    p = parse_model_arm(arm)
    return {**p, "streamed": True} if p is not None and STREAM else p


def arm_target(arm: str) -> str:
    """The model file this arm's server loads (`-m`): BENCH_ALT_MODEL for a name
    with BENCH_MODEL_SUFFIX, MODEL_TARGET for any other."""
    p = parse_arm(arm)
    if p and p.get("model2"):
        return ALT_MODEL2
    return ALT_MODEL if p and p.get("alt_model") else TARGET


def arm_is_model2(arm: str) -> bool:
    """True when the name carries BENCH_MODEL2_SUFFIX: Phase N's second model."""
    p = parse_arm(arm)
    return bool(p and p.get("model2"))


def arm_arch(arm: str) -> str | None:
    """Phase N: the architecture the arm's file's header gives, or None outside Phase N."""
    if not MODEL2_SUFFIX:
        return None
    return MODEL2_ARCH if arm_is_model2(arm) else MODEL_ARCH


def parse_model_arm(arm: str) -> dict | None:
    """`parse_bin_arm`, and under BENCH_MODEL_SUFFIX `alt_model`: whether the arm
    loads BENCH_ALT_MODEL, the suffix resolved before the build's, a real arm
    winning as at every step. Without BENCH_MODEL_SUFFIX the dict is as it was, so
    a manifest's `arm_names` is unchanged for every run before Phase M."""
    if MODEL2_SUFFIX and arm not in ARMS and arm.endswith(MODEL2_SUFFIX) and len(arm) > len(MODEL2_SUFFIX):
        p = parse_bin_arm(arm[:-len(MODEL2_SUFFIX)])
        return None if p is None else {**p, "alt_model": False, "model2": True}
    two = {"model2": False} if MODEL2_SUFFIX else {}
    if MODEL_SUFFIX and arm not in ARMS and arm.endswith(MODEL_SUFFIX) and len(arm) > len(MODEL_SUFFIX):
        p = parse_bin_arm(arm[:-len(MODEL_SUFFIX)])
        return None if p is None else {**p, "alt_model": True, **two}
    p = parse_bin_arm(arm)
    return {**p, "alt_model": False, **two} if p is not None and MODEL_SUFFIX else p


def parse_bin_arm(arm: str) -> dict | None:
    """`parse_arm_names`, and under BENCH_BIN_SUFFIX `alt_bin`: whether the arm
    runs on BENCH_ALT_SERVER_BIN. The suffix is resolved first, a real arm
    winning as at every step. Without the suffix the dict is as it was, so a
    manifest's `arm_names` is unchanged for every run before Phase H."""
    if BIN_SUFFIX and arm not in ARMS and arm.endswith(BIN_SUFFIX) and len(arm) > len(BIN_SUFFIX):
        p = parse_arm_names(arm[:-len(BIN_SUFFIX)])
        return None if p is None else {**p, "alt_bin": True}
    p = parse_arm_names(arm)
    return {**p, "alt_bin": False} if p is not None and BIN_SUFFIX else p


def arm_is_streamed(arm: str) -> bool:
    """Phase I: whether this arm's requests are streamed (BENCH_STREAM=on and no
    BENCH_NOSTREAM_SUFFIX); False in every run before it."""
    p = parse_arm(arm)
    return bool(STREAM and p and p.get("streamed"))


def parse_arm_names(arm: str) -> dict | None:
    """`{"base", "hardcap", "concurrency", "alt_pin"}` for an arm name, or None.

    `concurrency` is the N of a `-c<N>` suffix, or None when the name has none.
    N is 2 to CONC_MAX without a leading zero: `-c1` would be a second name for
    the arm without a suffix, and `-c04` a second spelling of `-c4`.
    """
    if arm in ARMS:
        return {"base": arm, "hardcap": False, "concurrency": None, "alt_pin": False}
    name, alt, conc, hard = arm, False, None, False
    if PIN_SUFFIX and name.endswith(PIN_SUFFIX) and len(name) > len(PIN_SUFFIX):
        name, alt = name[:-len(PIN_SUFFIX)], True
    if name not in ARMS:
        m = re.fullmatch(r"(.+)-c([0-9]+)", name)
        if m:
            if not re.fullmatch(r"[1-9][0-9]*", m.group(2)) or not 2 <= int(m.group(2)) <= CONC_MAX:
                return None
            name, conc = m.group(1), int(m.group(2))
    if name not in ARMS and HARDCAP_SUFFIX and name.endswith(HARDCAP_SUFFIX) \
            and len(name) > len(HARDCAP_SUFFIX):
        name, hard = name[:-len(HARDCAP_SUFFIX)], True
    if name not in ARMS:
        return None
    return {"base": name, "hardcap": hard, "concurrency": conc, "alt_pin": alt}


def arm_is_hardcap(arm: str) -> bool:
    """True when the name carries BENCH_HARDCAP_SUFFIX (see `parse_arm`)."""
    p = parse_arm(arm)
    return bool(p and p["hardcap"])


def arm_is_alt_pin(arm: str) -> bool:
    """True when the name carries BENCH_PIN_SUFFIX (see `parse_arm`)."""
    p = parse_arm(arm)
    return bool(p and p["alt_pin"])


def arm_is_alt_bin(arm: str) -> bool:
    """True when the name carries BENCH_BIN_SUFFIX (see `parse_arm`)."""
    p = parse_arm(arm)
    return bool(p and p.get("alt_bin"))


def arm_server_bin(arm: str) -> str:
    """The llama-server this arm's server runs: BENCH_ALT_SERVER_BIN for a name
    with BENCH_BIN_SUFFIX, LLAMA_SERVER_BIN for any other."""
    return ALT_SERVER if arm_is_alt_bin(arm) else SERVER


def arm_build(arm: str) -> str | None:
    """Phase H: the build of bench/h_builds.py an arm runs on, or None outside Phase H."""
    if not H_BUILDS:
        return None
    return H_ALT_BUILD if arm_is_alt_bin(arm) else H_STOCK_BUILD


def arm_own_concurrency(arm: str) -> int | None:
    """The N of the arm's `-c<N>` suffix, or None when it has none."""
    p = parse_arm(arm)
    return p["concurrency"] if p else None


def arm_concurrency(arm: str) -> int:
    """Requests this arm keeps in flight: its own N, else BENCH_CONCURRENCY."""
    return arm_own_concurrency(arm) or CONCURRENCY


def arm_ctx(arm: str) -> str:
    """The `-c` this arm's server gets: BENCH_CTX per slot for a `-c<N>` arm."""
    n = arm_own_concurrency(arm)
    return str(int(CTX) * n) if n else CTX


def arm_spec_type(arm: str) -> str | None:
    """The `--spec-type` the arm's flags give its server, or None."""
    flags = ARMS.get(arm_base(arm), [])
    if "--spec-type" not in flags:
        return None
    i = flags.index("--spec-type")
    return flags[i + 1] if i + 1 < len(flags) else None


# The types whose start `server_log_facts` can read exactly: at a274a3948 each
# prints `statistics <type>:` under the name it was given. Not mapped, so not
# checked: the DFlash family, since `--spec-type draft-dflash` runs whichever
# head the draft model carries and prints that head's name
# (common/speculative.cpp:3378-3415), and any other type. Under
# BENCH_FLAVOR=legacy no log check applies at all: those builds print other
# lines, and their runs were validated without them.
SPEC_START_MAPPED = ("draft-mtp", "draft-simple", "ngram-cache", "ngram-mod", "ngram-map-k",
                     "ngram-map-k4v", "ngram-simple")


def arm_spec_check(arm: str) -> str | None:
    """The type whose start the log must show for this arm, or None when unchecked."""
    t = arm_spec_type(arm)
    return t if FLAVOR == "master" and t in SPEC_START_MAPPED else None


def arm_cpus(arm: str) -> str:
    """The cpu list this arm's server is launched on, or "" for no pinning."""
    if not (PIN_CPUS or PIN_ALT_CPUS):
        return ""
    return PIN_ALT_CPUS if arm_is_alt_pin(arm) else PIN_CPUS


def arm_base(arm: str) -> str:
    """The arm whose server flags this one runs with.

    Every suffix is stripped (`parse_arm`); they are independent dimensions and
    an arm may carry any of them, so resolving one must not hide another. A
    name that does not resolve is returned as it is, and the lookup in ARMS
    that follows fails on it.
    """
    p = parse_arm(arm)
    return p["base"] if p else arm



# ---------------------------------------------------------------- utils ----

def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def runner_sha256() -> str:
    """This file's own hash. The manifest records which binary answered and
    which model it loaded; without this it does not record which harness asked.
    Run O2's identity fields were empty because of a regex in this file, and
    nothing in its output said which version of the file that was."""
    try:
        return sha256(__file__)
    except Exception:  # noqa: BLE001
        return ""


def prompt_set_sha256() -> str:
    """Hash of the prompt set as sent, not of its name.

    `prompt_set: v1` in a manifest is a label; two runs can carry the same label
    and different prompts if the list is edited between them, and every
    cross-run comparison in this repository assumes they cannot.
    """
    canon = json.dumps(PROMPTS, sort_keys=True, ensure_ascii=False,
                       separators=(",", ":")).encode("utf-8")
    if PROMPT_SET_NAME == "longctx":
        # Phase G: the manifest the prompts were checked against, and what each
        # request is expected to be, as well as the text sent
        canon += json.dumps({"manifest_sha256": G_MANIFEST_SHA, "meta": G_META}, sort_keys=True,
                            separators=(",", ":")).encode("utf-8")
    elif PROMPT_SET_NAME == "h100":
        # Phase H: the file the prompts were read from, and each request's limit
        canon += json.dumps({"file_sha256": H_FILE_SHA, "meta": G_META}, sort_keys=True,
                            separators=(",", ":")).encode("utf-8")
    return sha256_bytes(canon)


def harness_tree_sha() -> dict:
    """Where the harness came from, when it is run from a checkout.

    The benchmark host has no clone of this repository - the runner is copied
    to it - so this is best-effort and `BENCH_HARNESS_SHA` is how the caller
    states it explicitly. Recorded as `declared` in that case, so a reader can
    tell an assertion from an observation.
    """
    declared = os.environ.get("BENCH_HARNESS_SHA", "").strip()
    if declared:
        return {"sha": declared, "source": "declared via BENCH_HARNESS_SHA"}
    try:
        out = subprocess.run(["git", "-C", str(Path(__file__).resolve().parent),
                              "rev-parse", "HEAD"],
                             capture_output=True, text=True, timeout=10)
        if out.returncode == 0 and out.stdout.strip():
            dirty = subprocess.run(["git", "-C", str(Path(__file__).resolve().parent),
                                    "status", "--porcelain"],
                                   capture_output=True, text=True, timeout=10).stdout
            return {"sha": out.stdout.strip(),
                    "dirty": bool(dirty.strip()),
                    "source": "git rev-parse in the harness directory"}
    except Exception:  # noqa: BLE001
        pass
    return {"sha": None, "source": "not a checkout and BENCH_HARNESS_SHA unset"}


# If set, every arm-run must report this commit / these library hashes, and the
# run aborts on the first that does not. Without it a binary swapped between
# arms is invisible: `server_lib_sha256` is taken once, at run start.
EXPECT_COMMIT = os.environ.get("BENCH_EXPECT_COMMIT", "").strip()
EXPECT_LIB = os.environ.get("BENCH_EXPECT_LIB_SHA256", "").strip().lower()
if EXPECT_LIB and not re.fullmatch(r"[0-9a-f]{64}", EXPECT_LIB):
    sys.exit(f"BENCH_EXPECT_LIB_SHA256={EXPECT_LIB!r} must be a full 64-character "
             f"sha256; a prefix would accept a library it was never checked against")

# Phase H (bench/H_HARNESS.md, items 1 and 4): two builds, each binary's commit,
# libraries and llama-server read from their record by bench/h_builds.py, whose
# sha256 the driver read from the registration (BENCH_BUILD_RECORD_SHA). The
# single values above cannot describe two binaries, so they are refused here.
H_BUILDS: dict = {}
H_EXPECT: dict = {}
H_STOCK_BUILD = H_ALT_BUILD = H_RECORD_REL = ""
H_RECORD_SHA = os.environ.get("BENCH_BUILD_RECORD_SHA", "").strip().lower()
# Phase J runs the #33778 build alone, its binaries held to the same record
if PROMPT_SET_NAME == "h100" or J_LONG:
    if J_LONG and os.environ.get("BENCH_PROMPT_FILE_SHA", "").strip():
        sys.exit("BENCH_PROMPT_FILE_SHA is Phase H's (BENCH_PROMPTS=h100), not Phase J's: its prompts are "
                 "Phase G's manifest's")
    if not BIN_SUFFIX:
        sys.exit("BENCH_PROMPTS=h100 runs two builds: it needs BENCH_ALT_SERVER_BIN and BENCH_BIN_SUFFIX")
    if not re.fullmatch(r"[0-9a-f]{64}", H_RECORD_SHA):
        sys.exit("BENCH_PROMPTS=h100 needs BENCH_BUILD_RECORD_SHA, the registered sha256 of the builds' "
                 "record, as 64 hex digits")
    if EXPECT_COMMIT or EXPECT_LIB:
        sys.exit("BENCH_EXPECT_COMMIT and BENCH_EXPECT_LIB_SHA256 are single values and BENCH_PROMPTS=h100 runs "
                 "two binaries: each one's commit and libraries are its record's (bench/h_builds.py)")
    _hb_spec = importlib.util.spec_from_file_location("h_builds", Path(__file__).resolve().parent / "h_builds.py")
    _hb = importlib.util.module_from_spec(_hb_spec)
    _hb_spec.loader.exec_module(_hb)
    if N_BUILD:
        # Phase N: one build, bench/n_builds.py's record; the two names of Phase H's builds are
        # both its name, so LLAMA_SERVER_BIN and BENCH_ALT_SERVER_BIN must both be its server
        _nb_spec = importlib.util.spec_from_file_location("n_builds", Path(__file__).resolve().parent / "n_builds.py")
        _nb = importlib.util.module_from_spec(_nb_spec)
        _nb_spec.loader.exec_module(_nb)
        _record_rel = _nb.RECORD_REL
        if T_RUN or W_RUN:
            _record_rel = _second_host().BUILD_RECORD
            if H_RECORD_SHA != _second_host().BUILD_RECORD_SHA:
                sys.exit(f"BENCH_{'T' if T_RUN else 'W'}_RUN=on: the second host's build record is sha256 "
                         f"{_second_host().BUILD_RECORD_SHA}, not {H_RECORD_SHA}")
        try:
            _n_build = _nb.read_record(H_RECORD_SHA, Path(__file__).resolve().parents[1], rel=_record_rel)
        except _nb.RecordError as e:
            sys.exit(f"bench/n_builds.py refuses the build's record: {e}")
        if BIN_SUFFIX != _nb.SUFFIX:
            sys.exit(f"BENCH_BIN_SUFFIX={BIN_SUFFIX!r} is not the build's, {_nb.SUFFIX!r} (bench/n_builds.py)")
        H_STOCK_BUILD = H_ALT_BUILD = _nb.BUILD
        H_RECORD_REL = _record_rel
        H_BUILDS = {_nb.BUILD: _n_build}
    else:
        try:
            H_BUILDS = _hb.read_record(H_RECORD_SHA, Path(__file__).resolve().parents[1])
        except _hb.RecordError as e:
            sys.exit(f"bench/h_builds.py refuses the builds' record: {e}")
        H_STOCK_BUILD, H_RECORD_REL = _hb.STOCK, _hb.RECORD_REL
        _alt = [b for b in _hb.BUILDS if b != _hb.STOCK]
        if len(_alt) != 1 or BIN_SUFFIX != f"-{_alt[0]}":
            sys.exit(f"BENCH_BIN_SUFFIX={BIN_SUFFIX!r} is not '-' and the name of the record's other build, {_alt}")
        H_ALT_BUILD = _alt[0]
    H_EXPECT = {b: {"commit": H_BUILDS[b]["commit"], "server": H_BUILDS[b]["server"],
                    "server_sha256": H_BUILDS[b]["files"]["llama-server"],
                    "lib_sha256": _hb.expected_lib_hashes(H_BUILDS[b])} for b in H_BUILDS}
else:
    for _name, _v in (("BENCH_ALT_SERVER_BIN", ALT_SERVER), ("BENCH_BIN_SUFFIX", BIN_SUFFIX),
                      ("BENCH_BUILD_RECORD_SHA", H_RECORD_SHA),
                      ("BENCH_PROMPT_FILE_SHA", os.environ.get("BENCH_PROMPT_FILE_SHA", "").strip())):
        if _v:
            sys.exit(f"{_name} is Phase H's (BENCH_PROMPTS=h100), not {PROMPT_SET_NAME}'s")


def h_identity_problems(who: str, build: str, ident: dict, libs: dict, healthy: bool) -> list[str]:
    """Phase H: what answered against its own build's record. The commit the log
    names must be a prefix of the build's, and the libraries beside the arm's
    binary the record's, whenever they were read; a server that produced rows
    without either is a problem as well, and a crash before them is the finding."""
    out = []
    want = H_EXPECT[build]
    got = ident.get("commit") or ""
    if (got or healthy) and not (len(got) >= 7 and want["commit"].startswith(got)):
        out.append(f"{who}: server reports commit {got!r}, not the {build} build's {want['commit'][:9]} "
                   f"(bench/h_builds.py)")
    if (libs or healthy) and libs != want["lib_sha256"]:
        exp = want["lib_sha256"]
        moved = sorted(k for k in set(libs) & set(exp) if libs[k] != exp[k])
        out.append(f"{who}: the libraries beside its binary are not the {build} build's record's - "
                   f"different: {moved}, added: {sorted(set(libs) - set(exp))}, removed: {sorted(set(exp) - set(libs))}")
    return out


# The map every arm-run is compared against, taken from the first one. Phase H
# runs two binaries, every file of whose builds differs, so it keeps one map per
# binary (`_LIB_BASELINES`): the two builds' maps are never compared with each other.
_LIB_BASELINE: dict | None = None
_LIB_BASELINES: dict[str, dict] = {}


def check_identity(arm: str, rep: int, ident: dict, libs: dict,
                   healthy: bool = True, instance: int | None = None) -> list[str]:
    """Compare what answered against what the caller said should answer. Under
    BENCH_RESUME=on an arm-run has instances, and the problems name the one."""
    bad: list[str] = []
    who = f"{arm} rep{rep}" if instance is None else f"{arm} rep{rep} instance {instance}"
    if H_BUILDS:
        bad += h_identity_problems(who, arm_build(str(arm)), ident, libs, healthy)
    if EXPECT_COMMIT:
        got = ident.get("commit") or ""
        if not got.startswith(EXPECT_COMMIT) and not EXPECT_COMMIT.startswith(got or "\0"):
            bad.append(f"{who}: server reports commit {got!r}, "
                       f"BENCH_EXPECT_COMMIT={EXPECT_COMMIT!r}")
    if EXPECT_LIB:
        impl = libs.get("libllama-server-impl.so", "")
        if impl != EXPECT_LIB:
            bad.append(f"{who}: libllama-server-impl.so is {impl[:16]!r}, "
                       f"BENCH_EXPECT_LIB_SHA256={EXPECT_LIB[:16]!r}")
    # What answered must have loaded the model the manifest names. The log line
    # and /props are two independent reads of the same fact; both are compared
    # when present, and neither is required, because a server that never
    # reached the loader has neither and the crash is the finding.
    # Phase M: the arm's own file (`arm_target`), and an MTP arm's draft context
    # created against it; a baseline creates none
    seen_identity = []
    want_model = arm_target(str(arm))
    want_name = ("BENCH_ALT_MODEL2" if arm_is_model2(str(arm)) else
                 "BENCH_ALT_MODEL" if want_model != TARGET else "MODEL_TARGET")
    # Phase N: the architecture the log names is the one the arm's file's header gives
    want_arch = arm_arch(str(arm))
    if want_arch and (ident.get("arch") or healthy) and ident.get("arch") != want_arch:
        bad.append(f"{who}: its log names the architecture {ident.get('arch')!r}, not its file's {want_arch!r}")
    for src, got in (("startup log", ident.get("model_path")),
                     ("/props", (ident.get("props") or {}).get("model_path"))):
        if got:
            seen_identity.append(src)
        if got and want_model and os.path.realpath(got) != os.path.realpath(want_model):
            bad.append(f"{who}: {src} says the target is {got!r}, "
                       f"{want_name}={want_model!r}")
    if MODEL_SUFFIX and (ident.get("model_path") or healthy):
        draft = ident.get("mtp_draft_model")
        if arm_spec_type(str(arm)) == "draft-mtp":
            if not isinstance(draft, str) or os.path.realpath(draft) != os.path.realpath(want_model):
                bad.append(f"{who}: its log creates the MTP draft context against {draft!r}, not "
                           f"{want_name}={want_model!r}")
        elif draft:
            bad.append(f"{who}: a server without MTP creates an MTP draft context, against {draft!r}")
    # A crashed arm-run has neither source and the crash is the finding. An
    # arm-run that produced rows and yet yielded no observed target identity is
    # a different thing: nothing then ties the numbers to the model the
    # manifest names, and comparing nothing used to pass.
    if healthy and not seen_identity:
        bad.append(f"{who}: the run produced results but neither the "
                   f"startup log nor /props yielded a target path, so nothing "
                   f"observed ties it to MODEL_TARGET")
    # `libllama-server-impl.so` is the server's own code, but it is not the only
    # thing that decides what a decode does: `libllama.so`, `libggml-cuda.so`
    # and `libggml-base.so` are all loaded, and swapping any of them between
    # arms changes the measurement while leaving the impl hash alone. The whole
    # map is pinned to the first arm-run of the run, so a mid-run rebuild fails
    # the arm that sees it rather than being averaged into the result.
    global _LIB_BASELINE
    if not libs:
        # a crashed arm-run never got far enough to hash anything; it is
        # already a failure and must not become the baseline for the rest
        return bad
    if H_BUILDS:
        # one map per binary, each pinned to the first arm-run on that binary
        b = arm_server_bin(str(arm))
        first = _LIB_BASELINES.setdefault(b, dict(libs))
        if libs != first:
            moved = sorted(k for k in set(libs) & set(first) if libs[k] != first[k])
            bad.append(f"{who}: the loaded shared libraries changed since the first arm-run on "
                       f"{b} - different: {moved}, added: {sorted(set(libs) - set(first))}, "
                       f"removed: {sorted(set(first) - set(libs))}")
        return bad
    if _LIB_BASELINE is None:
        _LIB_BASELINE = dict(libs)
    elif libs != _LIB_BASELINE:
        added = sorted(set(libs) - set(_LIB_BASELINE))
        gone = sorted(set(_LIB_BASELINE) - set(libs))
        moved = sorted(k for k in set(libs) & set(_LIB_BASELINE)
                       if libs[k] != _LIB_BASELINE[k])
        bad.append(f"{who}: the loaded shared libraries changed since "
                   f"the first arm-run of this run - "
                   f"different: {moved}, added: {added}, removed: {gone}")
    return bad


def _server_lib_hashes(server_bin: str | None = None) -> dict:
    """Hash every shared object beside the server binary, de-duplicated by the
    file the symlink resolves to. Both `libfoo.so` and `libfoo.so.0` are present
    for most of them and they are the same file. `server_bin` is an arm's own
    binary (`arm_server_bin`); unset, LLAMA_SERVER_BIN."""
    binary = SERVER if server_bin is None else server_bin
    if not binary:
        return {}
    seen: dict[str, str] = {}
    by_target: dict[str, str] = {}
    for p in sorted(Path(binary).parent.glob("*.so*")):
        try:
            real = str(p.resolve())
        except OSError:
            continue
        if real in by_target:
            continue
        by_target[real] = p.name
        seen[p.name] = sha256(real)
    return seen


# Keyed on IDENTITY, not on path. There is no run-level moment at which to hash
# the mapped set: the server starts per arm-run and nothing is mapped before it.
# So the first arm-run pays for the whole set and the rest pay nothing, while a
# library swapped between two arms gets a new key and is hashed again. Keying on
# path alone would have kept the first hash and reported a swap as no change,
# which is the defect this exists to catch.
_MAPPED_SHA: dict[tuple, str] = {}


def _mapped_objects(pid: int) -> dict:
    """Every shared object the process has actually mapped, with its identity.

    `server_lib_sha256` hashes the directory beside the binary, which answers what
    is THERE and not what was LOADED. On this bench host the two differ in a way
    that matters: the server needs `libcudart.so.12` and `libcublas.so.12`, no
    CUDA toolkit is installed, its `RUNPATH` names only its own build directory,
    and the only copies of those two on the machine are pip wheels inside
    unrelated Python virtual environments. The CUDA runtime under every published
    run here therefore came from a library path nothing recorded, and no listing
    of a directory could have shown it.

    Shared objects only. llama.cpp mmaps the model by default, so a 21 GiB gguf is
    a file-backed mapping as well; its hash is already `target_sha256` and hashing
    it here would add twenty one gigabytes per arm-run to a measurement.

    On failure this returns a dict with an `error` key rather than an empty one. An
    empty dict reads as "nothing was mapped", which is false for any dynamically
    linked process and is exactly the invisible absence that let the CUDA runtime
    go unrecorded for seventy eight runs.
    """
    try:
        raw = Path(f"/proc/{pid}/maps").read_text(encoding="utf-8")
    except OSError as e:
        return {"error": f"/proc/{pid}/maps unreadable: {e}"}
    out: dict = {}
    for line in raw.splitlines():
        # Five fields and then the path, which may itself contain spaces: split
        # once at most five times. `line.split()` cut a path with a space in two
        # and dropped it, and cut " (deleted)" into a field of its own, so the
        # test for it below could never be true.
        parts = line.split(maxsplit=5)
        if len(parts) < 6:
            continue
        path = parts[5]
        deleted = path.endswith(" (deleted)")
        if deleted:
            path = path[:-len(" (deleted)")]
        # a sixth field that is not an absolute path is a pseudo-mapping like [heap]
        if not path.startswith("/"):
            continue
        if ".so" not in Path(path).name:
            continue
        if path in out:
            continue
        # The kernel appends " (deleted)" when the mapped file is gone from its
        # path, which is also what replacing it looks like. Hashing the path then
        # describes a file the process never loaded, so it is an error.
        if deleted:
            out[path] = {"error": "mapped, then deleted or replaced on disk, so "
                                  "the path no longer holds what was loaded"}
            continue
        try:
            st = os.stat(path)
        except OSError as e:
            out[path] = {"error": f"stat failed: {e}"}
            continue
        key = (path, st.st_size, st.st_mtime_ns, st.st_ino, st.st_dev)
        if key not in _MAPPED_SHA:
            _MAPPED_SHA[key] = sha256(path)
        out[path] = {"size": st.st_size, "mtime_ns": st.st_mtime_ns,
                     "inode": st.st_ino, "sha256": _MAPPED_SHA[key]}
    if not out:
        return {"error": f"no shared object mapped by pid {pid}, which cannot be "
                         f"true of a dynamically linked process"}
    return out


def moved_models(manifest: dict, after: dict) -> list[str]:
    """Each model hash that differs between the start of a run and its end.

    `target_files` is compared file by file, so the message names the split
    that changed; the scalar fields are compared as values.
    """
    out = []
    for k, v in after.items():
        before = manifest.get(k)
        if before == v:
            continue
        if k == "target_files":
            b = {x.get("path"): x.get("sha256") for x in before or []}
            a = {x.get("path", "error"): x.get("sha256", x.get("error")) for x in v}
            for path in sorted(set(b) | set(a)):
                if b.get(path) != a.get(path):
                    out.append(f"{path}: {str(b.get(path))[:12]} -> {str(a.get(path))[:12]}")
        else:
            out.append(f"{k} {str(before)[:12]} -> {str(v)[:12]}")
    return out


def hash_target_files(path: str) -> list[dict]:
    """Path and sha256 of every split, or one `error` entry if a split is gone.

    For the end-of-run check, which must write its record whatever it finds.
    """
    try:
        return [{"path": f, "sha256": sha256(f)} for f in target_files(path)]
    except SystemExit as e:
        return [{"error": str(e)}]


def target_files(path: str) -> list[str]:
    """Every file of a split GGUF, in split order, or the path alone if unsplit.

    llama.cpp loads the other splits from the name of the first, so hashing
    `MODEL_TARGET` alone recorded one of Qwen4's two files: the one without the
    n-gram table. A missing split is a refusal, not a smaller hash list.
    """
    m = re.search(r"-(\d{5})-of-(\d{5})\.gguf$", path)
    if not m:
        return [path]
    n = int(m.group(2))
    stem = path[:m.start()]
    files = [f"{stem}-{i:05d}-of-{n:05d}.gguf" for i in range(1, n + 1)]
    missing = [f for f in files if not os.path.isfile(f)]
    if missing:
        sys.exit(f"MODEL_TARGET is split into {n} files and these are missing: {missing}")
    return files


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


# A multi-hour matrix can be biased by the GPU downclocking as it heats, and by
# whether the card is overclocked or power-capped at all. Two snapshots per arm
# plus the always-on trace from bench/gpu_telemetry.sh make that testable rather
# than assumed. `clocks_event_reasons.active` is a bitmask: 0x1 GpuIdle,
# 0x2 ApplicationsClocks, 0x4 SwPowerCap, 0x8 HwSlowdown, 0x20 SwThermal,
# 0x40 HwThermal, 0x80 HwPowerBrake. Comparing power.limit against
# power.default_limit is the OC fingerprint.
GPU_FIELDS = (
    "index,name,memory.used,utilization.gpu,"
    "clocks.current.graphics,clocks.max.graphics,"
    "clocks.current.sm,clocks.current.memory,clocks.max.memory,"
    "power.draw,power.limit,power.default_limit,power.max_limit,"
    "temperature.gpu,pstate,clocks_throttle_reasons.active,"
    # WHICH CARD. Appended on 2026-10-02, and not cosmetic: this repository holds
    # measurements from at least three physically distinct RTX 3090s -- the v1 host
    # had two of them and the bench host is a third -- and the only card identifier
    # any committed run recorded was `name`, which is "NVIDIA GeForce RTX 3090" on
    # every one. Nothing in the tree could say which card produced any figure, and
    # a bandwidth or a temperature is a property of one card and its cooling.
    #
    # Appended rather than inserted: both consumers read this snapshot through the
    # manifest's own `gpu_fields` by NAME, so position does not matter to them, and
    # appending cannot move a field for anything that reads by index.
    "uuid"
)


def nvidia_smi() -> str:
    try:
        return subprocess.check_output(
            ["nvidia-smi", f"--query-gpu={GPU_FIELDS}", "--format=csv,noheader"],
            text=True, timeout=20).strip()
    except Exception as e:  # noqa: BLE001
        return f"unavailable: {e}"


# `bench/vram_temp.py`, which reads the GDDR6X temperature NVML does not expose.
# Beside this file so a run cannot be measured with a copy the repository does not
# hold: that is the shape ERRATA A16's addendum was in for a day.
def _vram_temp_tool() -> str:
    """Beside this file, resolved when needed rather than at import.

    `Path(__file__)` at module level broke a test that execs this module's prelude
    to read a constant out of it, because that context has no `__file__`. A harness
    whose prelude cannot be read without being a file on disk is a harness its own
    tests cannot inspect.
    """
    return str(Path(__file__).resolve().parent / "vram_temp.py")


def _gpu_pci() -> str:
    """The PCI address of the card this run measures, or why it has none.

    `vram_temp.py` reads the card at the address it is given and at
    `0000:01:00.0` when given none, and it used to be given none: `GPU_PCI` in
    this process's environment never reached it, because `sudo` resets the
    environment. On a host with two cards and `BENCH_GPU=1`, the record would
    have carried the other card's memory temperature under this card's name.

    A device that is not a UUID or a PCI address is a CUDA index, and CUDA
    numbers devices fastest first unless `CUDA_DEVICE_ORDER=PCI_BUS_ID`, while
    `nvidia-smi -i` numbers them in bus order. Only with one card, or with the
    bus order set, do the two agree; otherwise this refuses rather than guesses.
    """
    try:
        listed = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=pci.bus_id", "--format=csv,noheader"],
            text=True, timeout=20).split()
        if not listed:
            return "unavailable: nvidia-smi lists no card"
        if len(listed) == 1:
            return listed[0]
        if (GPU.isdigit()
                and os.environ.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID"):
            return (f"unavailable: {len(listed)} cards and BENCH_GPU={GPU} is a "
                    f"CUDA index, which need not be nvidia-smi's index unless "
                    f"CUDA_DEVICE_ORDER=PCI_BUS_ID")
        got = subprocess.check_output(
            ["nvidia-smi", "-i", GPU, "--query-gpu=pci.bus_id",
             "--format=csv,noheader"], text=True, timeout=20).split()
        if len(got) != 1:
            return f"unavailable: BENCH_GPU={GPU} names {len(got)} cards"
        return got[0]
    except Exception as e:                                        # noqa: BLE001
        return f"unavailable: {e}"


def vram_temp() -> float | str:
    """The GDDR6X temperature, or the reason there is none.

    Through `sudo -n`, because mapping a PCI BAR needs `CAP_SYS_RAWIO` and this
    process does not have it. `-n` so a host without passwordless sudo fails at
    once instead of waiting on a prompt no one will answer, and a timeout as well,
    because a measurement must not be able to stall on an instrument.

    Same shape as `nvidia_smi()`: an instrument the run could not reach is recorded
    as the REASON it could not. A missing field and a field that says why are not
    the same evidence, and ERRATA A16 is an entry about a quantity nothing
    recorded.
    """
    if T_RUN or W_RUN:
        return f"unavailable: Phase {'T' if T_RUN else 'W'} reads none, as reading it needs root"
    pci = _gpu_pci()
    if pci.startswith("unavailable: "):
        return pci
    try:
        out = subprocess.check_output(
            ["sudo", "-n", sys.executable, _vram_temp_tool(), "--pci", pci],
            text=True, timeout=20, stderr=subprocess.STDOUT)
        return float(out.strip())
    except subprocess.CalledProcessError as e:
        # The tool writes WHY it could not read the sensor -- the permission,
        # the kernel's strict devmem policy, the remedy -- and the exit status
        # alone says none of it.
        why = " ".join((e.output or "").split())[:300]
        return f"unavailable: exit {e.returncode}: {why or 'no output'}"
    except Exception as e:                                        # noqa: BLE001
        return f"unavailable: {e}"


def _wall_offset() -> float:
    """Seconds to add to a `time.perf_counter()` value to get a Unix timestamp.

    `perf_counter`'s origin is arbitrary, so a row's `t_start` means nothing to
    anything outside this process. The sampler writes nvidia-smi's wall clock, and
    run T4's complete five-second trace therefore cannot be attributed to any
    arm-run: the thermal profile across ERRATA A16's step is not recoverable from
    what that run recorded, which is the first prerequisite
    `PROSPECTIVE_PLAN_Z_MEMORY_STATE.md` lists.
    """
    return time.time() - time.perf_counter()


def _iso(unix: float) -> str:
    """A Unix timestamp as ISO-8601 with an offset, to milliseconds.

    NOT nvidia-smi's spelling. The eighteen traces this repository holds carry
    THREE: `2026-08-25T20:57:07+08:00` from the full schema's wall prefix,
    `2026/08/26 20:32:51.659` from nvidia-smi, and `2026/08/2601:47:50.693` from an
    older compact schema that stripped every space in the row. Emitting one of them
    here would suggest a join is a string comparison, and it would be a string
    comparison that silently matches nothing for two thirds of the traces.

    So the arm-run side is unambiguous -- an epoch float beside this, and
    `bench/check_telemetry_cover.py` holds the one parser that reads all three on
    the trace side. This spelling is the manifest's own, which `fromisoformat`
    reads.
    """
    whole, ms = divmod(int(round(unix * 1000)), 1000)
    return (time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(whole))
            + f".{ms:03d}" + time.strftime("%z", time.localtime(whole)))


def _wall_window(rows: list, off_before: float, off_after: float) -> dict:
    """What a trace needs to be joined to this arm-run.

    Both offsets, because the wall clock can be slewed under a run and a reader is
    entitled to see whether it was; `offset_drift_s` is their difference and is the
    size of that correction. The window is the REQUEST window, from the first
    request to start to the last to finish, because that is the interval a sample
    either falls in or does not.
    """
    out = {"monotonic_offset_before": off_before,
           "monotonic_offset_after": off_after,
           "offset_drift_s": off_after - off_before}
    timed = [r for r in rows
             if isinstance(r.get("t_start"), (int, float))
             and isinstance(r.get("t_end"), (int, float))]
    if timed:
        t0 = min(r["t_start"] for r in timed) + off_before
        t1 = max(r["t_end"] for r in timed) + off_after
        # the epoch floats are what a join uses; the strings are for a reader
        out["requests_started_unix"] = t0
        out["requests_ended_unix"] = t1
        out["requests_started"] = _iso(t0)
        out["requests_ended"] = _iso(t1)
    return out


def port_is_free(port: int) -> bool:
    """True if nothing is listening on the port.

    Checked before every spawn. Without it a stale server left on the configured
    port answers /health, `wait_health` returns before it ever looks at the
    process it just started, and the whole arm-run is measured against the wrong
    binary and the wrong model while the manifest records the intended ones.
    """
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sk:
        sk.settimeout(1.0)
        return sk.connect_ex(("127.0.0.1", port)) != 0


def server_identity(log_path: Path) -> dict:
    """Read back who actually answered, from the server's own startup log."""
    out: dict = {}
    try:
        text = log_path.read_text(errors="replace")[:400_000]
    except Exception:  # noqa: BLE001
        return out
    # `common_params_print_info: build 10622 (3737e4137) with GNU ...` - no colon
    # after `build`. The first version of this required one and silently matched
    # nothing, so all 81 arm-runs of run O2 recorded an empty identity.
    if m := re.search(r"\bbuild\s+(\d+)\s+\(([0-9a-f]{7,40})\)", text):
        out["build"] = m.group(1)
        out["commit"] = m.group(2)
    # `llama_model_loader: loaded meta data with 45 key-value pairs and 579
    # tensors from /path/to.gguf (version GGUF V3 (latest))`. The first version
    # of this looked for "loaded meta data from", which is not what llama.cpp
    # has ever printed, so `model_path` was silently absent from every arm-run
    # identity ever recorded and nothing noticed - the field was only ever read
    # when it was present.
    for key, pat in (("model_path",
                      r"llama_model_loader: loaded meta data with .*? tensors "
                      r"from (.+?) \(version"),
                     ("arch", r"general\.architecture\s*(?:str|=)\s*=?\s*(\w+)")):
        if m := re.search(pat, text):
            out[key] = m.group(1).strip()
    # Phase M: the file an MTP server's draft context is created against
    # (`creating MTP draft context against the target model '<path>'`), recorded only
    # under BENCH_MODEL_SUFFIX so that every earlier record is as it was
    if MODEL_SUFFIX:
        got = M_DRAFT_CONTEXT.findall(text)
        out["mtp_draft_model"] = got[0] if len(got) == 1 else (None if not got else got)
    return out


def n_warmup_problem(inst: dict) -> str | None:
    """Phase N (bench/N_HARNESS.md, item 3): why a server may not be sent a measured request, or
    None. With `draft-mtp` at the registered commit a request's output depends on whether its
    server has already served a request (llama.cpp issue 34210: a pending hidden row is not
    reset), so every measured request follows a completed warm-up on its own server."""
    w = inst.get("warmup")
    if not (isinstance(w, dict) and w.get("ok") is True):
        return f"server instance {inst.get('instance')} has completed no warm-up request ({w!r})"
    return None


def n_pilot_facts(pid: int, think: bool = True) -> dict:
    """Phase N's load pilot (bench/N_HARNESS.md, item 4), read once a server has answered its
    warm-up: the server's resident memory and the host's available memory, in MiB, and the end
    of the prompt the server renders for the first prompt (`/apply-template`), which the control
    compares with the opening the file's own template gives. Nothing timed. Phase P: with `think`
    False (a -think0 arm) the prompt is rendered with the template variable its requests carry, and
    the control looks for an empty think block at its end; `rendered_think` says which."""
    out: dict = {"rss_mib": None, "host_available_mib": None, "rendered_tail": None, "error": None}
    try:
        m = re.search(r"^VmRSS:\s+(\d+) kB", Path(f"/proc/{pid}/status").read_text(), re.M)
        out["rss_mib"] = int(m.group(1)) // 1024 if m else None
        m = re.search(r"^MemAvailable:\s+(\d+) kB", Path("/proc/meminfo").read_text(), re.M)
        out["host_available_mib"] = int(m.group(1)) // 1024 if m else None
    except OSError as e:
        out["error"] = f"{type(e).__name__}: {e}"
    _, sysmsg, usermsg = PROMPTS[0]
    tb: dict = {"messages": [{"role": "system", "content": sysmsg}, {"role": "user", "content": usermsg}]}
    if not think:
        if not P_RUN:
            raise ValueError("a prompt rendered with thinking off is Phase P's (BENCH_P_RUN=on)")
        tb["chat_template_kwargs"] = {"enable_thinking": False}
    if P_RUN:
        out["rendered_think"] = think
    body = json.dumps(tb).encode()
    try:
        req = urllib.request.Request(f"http://127.0.0.1:{PORT}/apply-template", data=body,
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=30) as r:
            prompt = json.loads(r.read().decode()).get("prompt")
        out["rendered_tail"] = prompt[-N_RENDERED_TAIL:] if isinstance(prompt, str) else None
        out["rendered_chars"] = len(prompt) if isinstance(prompt, str) else None
    except Exception as e:  # noqa: BLE001 - recorded; the control refuses a pilot without it
        out["error"] = f"{type(e).__name__}: {e}"
    return out


# how much of a rendered prompt's end the pilot keeps: more than either template's opening
N_RENDERED_TAIL = 64
M_DRAFT_CONTEXT = re.compile(r"creating MTP draft context against the target model '([^'\n]+)'")


# a request's `-lv 4` sampler block: its values' line (common_params_sampling::print)
Q_SAMPLER = re.compile(r"top_k = (-?\d+), top_p = ([-\d.]+), min_p = ([-\d.]+),.*?temp = ([-\d.]+)")


def q_sampler_lines(text: str) -> list[dict]:
    """Phase Q: every `-lv 4` sampling line of a server's log, in order: one a task launched."""
    return [{"top_k": int(m[1]), "top_p": float(m[2]), "min_p": float(m[3]), "temp": float(m[4])}
            for m in Q_SAMPLER.finditer(text)]


def q_props_sampling(port: int) -> dict:
    """Phase Q: the sampling `/props` gives as the server's defaults (`default_generation_settings`'s
    `params`), what a request that names none would run with; an `error` when it cannot be read."""
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/props", timeout=10) as r:
            d = json.loads(r.read().decode())
        p = (d.get("default_generation_settings") or {}).get("params") or {}
        return {k: p.get(k) for k in _q_plan().PROPS_KEYS}
    except Exception as e:  # noqa: BLE001
        return {"error": str(e)}


def server_props(port: int) -> dict:
    """Ask the server what it loaded, rather than trusting the command line.

    argv says what was requested. `/props` says what answered, and the two can
    differ - a stale server on the port, a symlink that moved, a path the
    fitter rewrote. `model_path` is in the props payload
    (`server-context.cpp:4489`), so there is no reason to infer it.
    """
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/props", timeout=10) as r:
            d = json.loads(r.read().decode())
    except Exception as e:  # noqa: BLE001
        return {"error": str(e)}
    out = {}
    for k in ("model_path", "n_ctx", "chat_template"):
        if k in d:
            out[k] = d[k] if k != "chat_template" else hashlib.sha256(
                str(d[k]).encode()).hexdigest()
    dm = d.get("default_generation_settings") or {}
    if isinstance(dm, dict) and "model" in dm:
        out.setdefault("model_path", dm["model"])
    return out


def wait_health(port: int, timeout: float = 300.0,
                proc: subprocess.Popen | None = None) -> float:
    """Block until /health answers, the server exits, or the timeout expires.

    Watching `proc` is the whole point of the second argument. Without it a
    server that aborts during startup - a compute-buffer OOM, a rejected GGUF -
    burns the full timeout doing nothing, and a matrix with a systematically
    failing arm spends `arms x repeats x timeout` seconds discovering the same
    failure over and over. Run K lost three minutes per dead arm to exactly
    this before the check was added.
    """
    t0 = time.perf_counter()
    url = f"http://127.0.0.1:{port}/health"
    while time.perf_counter() - t0 < timeout:
        # Liveness BEFORE readiness. The other order accepts a 200 from whatever
        # happens to own the port, including a server this run did not start.
        if proc is not None and server_exited(proc):
            raise RuntimeError(
                f"llama-server exited with code {server_returncode(proc)} after "
                f"{time.perf_counter() - t0:.1f}s without becoming healthy")
        try:
            with urllib.request.urlopen(url, timeout=3) as r:
                if r.status == 200:
                    return time.perf_counter() - t0
        except Exception:  # noqa: BLE001
            pass
        if proc is not None and server_exited(proc):
            raise RuntimeError(
                f"llama-server exited with code {server_returncode(proc)} after "
                f"{time.perf_counter() - t0:.1f}s without becoming healthy")
        time.sleep(0.5)
    raise RuntimeError(f"llama-server not ready after {timeout}s")


def server_cmd(extra: list[str], args_of_arm: list[str] | None = None, cpus: str = "",
               n_parallel: int | None = None, server_bin: str | None = None,
               model: str | None = None, draft_sampling: str | None = None) -> list[str]:
    """The server's whole argv for an arm's flags, without starting anything.

    `n_parallel` is an arm's own concurrency (its `-c<N>` suffix), or None.
    `server_bin` is the arm's binary (`arm_server_bin`); unset, LLAMA_SERVER_BIN.
    `model` is the arm's model file (`arm_target`, Phase M); unset, MODEL_TARGET.
    bench/run_d.sh's preflight builds every arm's argv with this and compares
    it with what analysis/d_report.py requires, before any GPU work.
    """
    args_of_arm = args_of_arm if args_of_arm is not None else extra
    binary = SERVER if server_bin is None else server_bin
    model = TARGET if model is None else model
    common = list(COMMON_ARGS)
    extra = [a for a in extra if a != KV_FP16]
    # An arm's own p_min (Phase E) takes the common flag's place: one flag, the
    # arm's value, where the untruncated arms have theirs.
    for f in OVERRIDABLE:
        if f in extra and f in common:
            i, j = extra.index(f), common.index(f)
            common[j + 1] = extra[i + 1]
            del extra[i:i + 2]
    if KV_FP16 in list(args_of_arm):
        # fp16 KV: drop the q8_0 cache-type flags entirely
        for f in ("-ctk", "-ctv"):
            i = common.index(f)
            del common[i:i + 2]
    # `taskset` execs the server in place, so `proc.pid` is the server's and the
    # driver's health wait, teardown and telemetry all still name the right
    # process. The thread count is explicit whenever the cpu set is, because
    # llama.cpp otherwise sizes its pool from the affinity mask and the two would
    # move together.
    if MODEL2_SUFFIX and model == ALT_MODEL2:
        # Phase N: the second model runs its counterpart's argv without this one flag and its value
        at = [i for i in range(len(common) - 1) if common[i:i + 2] == MODEL2_DROP]
        if len(at) != 1:
            raise ValueError(f"the server's argv holds {' '.join(MODEL2_DROP)} {len(at)} times, not once: "
                             f"BENCH_MODEL2_DROP names the flag the second model's arms run without")
        del common[at[0]:at[0] + 2]
    cmd = (["taskset", "-c", cpus] if cpus else []) + [
        binary, "-m", model, "--host", "127.0.0.1", "--port", str(PORT)]
    if THREADS:
        cmd += ["-t", THREADS, "-tb", THREADS]
    # After `-t`, because these are the same threadpool's parameters and argv
    # should show them together. Passed only when asked for: a run that does not
    # set them is recorded as not setting them, and the null in the record is what
    # says the library default applied.
    #
    # `--poll-batch` goes with `--poll`, always. `-tb` above gives the batch
    # parameters a thread count of their own, and `postprocess_cpu_params`
    # (common/common.cpp at 3737e4137) copies `--poll` into them only when that
    # count is unset; so `--poll` alone would leave the batch pool at 50, the two
    # parameter sets would no longer match, a second pool would be built, and
    # every speculative verification -- a batch of the sampled token and the
    # draft -- would run on the pool the flag did not reach. Neither reaches an
    # OpenMP build at all, which is what the binary here is: see `ARM_ENV`.
    if POLL:
        cmd += ["--poll", POLL, "--poll-batch", POLL]
    if CPU_STRICT:
        cmd += ["--cpu-strict", CPU_STRICT]
    if FIT and FIT_TARGET:
        cmd += ["--fit-target", FIT_TARGET]
    if n_parallel is not None:
        # An arm's own level (Phase D, D3). Unlike BENCH_CONCURRENCY below, the
        # total context is scaled, so every one of the N slots keeps BENCH_CTX:
        # the registration compares a server of four 16384-token slots with
        # Phase A's one. main() refuses a run that mixes this with
        # BENCH_CONCURRENCY or leaves the other arms without --parallel 1.
        if n_parallel < 2:
            raise ValueError(f"an arm's own concurrency must be 2 or more, not {n_parallel}")
        cmd += ["--parallel", str(n_parallel), "-cb"]
        common[common.index("-c") + 1] = str(int(CTX) * n_parallel)
    elif CONCURRENCY > 1:
        # Total -c is held at 16384 rather than scaled by N, so VRAM and model
        # placement stay identical across concurrency levels; llama.cpp splits
        # it into N slots, and 16384/8 = 2048 per slot is still far more than
        # this workload uses (longest prompt + 300 generated tokens). Holding
        # the memory footprint constant is the control that matters here.
        cmd += ["--parallel", str(CONCURRENCY), "-cb"]
    elif PIN_SLOTS:
        # one request at a time on one slot; unset, llama-server opens 4
        cmd += ["--parallel", "1"]
    cmd += common + [a.replace("{DRAFT}", DRAFT).replace("{DFLASH}", DFLASH)
                     .replace("{MTP}", MTP)
                     for a in extra]
    twice = repeated_flags(cmd, binary)
    if twice:
        # llama.cpp keeps the last of a repeated flag, and the record would hold both
        raise ValueError(f"the server's argv would carry {', '.join(twice)} more than once")
    if draft_sampling is not None:
        # Phase Q: the common argv's `--spec-draft-sampling greedy` takes the arm's value, in its place
        tail = cmd.index(binary)
        at = [k for k in range(tail, len(cmd) - 1) if cmd[k] == "--spec-draft-sampling"]
        if len(at) != 1:
            raise ValueError(f"--spec-draft-sampling is in the server's argv {len(at)} times, not once, so a "
                             f"-prob arm's value has no place")
        cmd[at[0] + 1] = draft_sampling
    return cmd


def repeated_flags(cmd: list[str], server_bin: str | None = None) -> list[str]:
    """Every flag the server's own argv (from the binary on) holds more than once.
    `server_bin` is the binary the argv starts, the arm's own; unset, LLAMA_SERVER_BIN.
    Cut anywhere else, taskset's `-c` and the server's would read as one flag twice."""
    binary = SERVER if server_bin is None else server_bin
    tail = cmd[cmd.index(binary):] if binary in cmd else cmd
    flags = [a for a in tail if re.match(r"--?[A-Za-z]", a)]
    return sorted({a for a in flags if flags.count(a) > 1})


def arm_server_cmd(arm: str) -> list[str]:
    """`server_cmd` for an arm name, as `run_arm` starts it."""
    flags = ARMS[arm_base(arm)]
    return server_cmd(flags, args_of_arm=flags, cpus=arm_cpus(arm), draft_sampling=arm_draft_sampling(arm),
                      n_parallel=arm_own_concurrency(arm),
                      server_bin=arm_server_bin(arm), model=arm_target(arm))


def start_server(extra: list[str], log_path: Path,
                 args_of_arm: list[str] | None = None,
                 cpus: str = "",
                 arm_env: dict[str, str] | None = None,
                 n_parallel: int | None = None,
                 server_bin: str | None = None,
                 model: str | None = None, draft_sampling: str | None = None) -> subprocess.Popen:
    """Start the server `server_cmd` describes, its output to `log_path`."""
    cmd = server_cmd(extra, args_of_arm, cpus, n_parallel, server_bin, model, draft_sampling)
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = GPU
    # Phase F's variables reach a server from its arm's own environment alone
    for k in GRAPH_ENV_NAMES:
        env.pop(k, None)
    env.update(arm_env or {})
    log_path.parent.mkdir(parents=True, exist_ok=True)
    if not port_is_free(PORT):
        raise RuntimeError(
            f"port {PORT} already has a listener. Refusing to start: a stale "
            f"server there would answer /health and this arm-run would measure "
            f"it while the manifest recorded the binary and models below.")
    return own_spawn(cmd, env, log_path)


# Every server is this runner's own child, started through bench/pdeath_exec.py, which asks the kernel to kill it
# when the thread that started it exits and then execs the server's argv in place. The recorded argv is the
# server's alone; the wrapper is recorded apart, in OUT/server_launcher.txt (`record_launcher`).
PDEATH_EXEC = Path(__file__).resolve().parent / "pdeath_exec.py"
SERVER_LAUNCHER = [sys.executable, "-I", "-S", str(PDEATH_EXEC)]
# where each server's identity (pid, pidfd inode) goes as it starts, for the driver's cleanup and its leak check:
# bench/own_signal.py's `PID INO WHAT` lines
OWNED = os.environ.get("BENCH_OWNED", "").strip()


# how long own_spawn waits for a server's wrapper to record it
RECORD_WAIT_S = 30


def own_spawn(cmd: list[str], env: dict, log_path: Path) -> subprocess.Popen:
    """Start cmd as this runner's own child, in a session of its own, from the main thread (PR_SET_PDEATHSIG
    follows the creating thread, not the process), through PDEATH_EXEC; open its pidfd before anything can reap
    it, and record its identity. The pidfd is how it is watched and signalled from then on (`server_exited`,
    `stop_server`); it is reaped by `reap_server` alone. No preexec_fn: it is not thread-safe."""
    if threading.current_thread() is not threading.main_thread():
        raise RuntimeError(f"a server is started from thread {threading.current_thread().name!r}: PR_SET_PDEATHSIG "
                           f"would follow that thread, not the runner, so servers are started from the main thread")
    rec = ["--record", OWNED] if OWNED else []
    with log_path.open("w") as log:
        proc = subprocess.Popen([*SERVER_LAUNCHER, str(os.getpid()), *rec, "--", *cmd], env=env, stdout=log,
                                stderr=subprocess.STDOUT, start_new_session=True)
    # the pid is this runner's unreaped child's, so the pidfd names that process and no other
    proc._pidfd = os.pidfd_open(proc.pid)  # type: ignore[attr-defined]
    proc._ino = os.fstat(proc._pidfd).st_ino  # type: ignore[attr-defined]
    proc._reaped = False  # type: ignore[attr-defined]
    proc._own_session = True  # type: ignore[attr-defined]
    proc._cmd = cmd  # type: ignore[attr-defined]
    if OWNED:
        # the wrapper records the process itself, before its exec: this runner goes on only once it has, so no
        # server of its runs unrecorded while the runner does anything else (a cleanup that stops the runner here
        # finds the record all the same: the wrapper, in a session of its own, is not stopped with it)
        line = f"{proc.pid} {proc._ino} server"
        end = time.monotonic() + RECORD_WAIT_S

        def recorded() -> bool:
            try:
                return line in Path(OWNED).read_text(encoding="utf-8").splitlines()
            except FileNotFoundError:
                return False
        while not recorded():
            if server_exited(proc) or time.monotonic() > end:
                # ended and reaped before the refusal: a wrapper left running could still exec a server that no
                # record names and no reference reaches
                try:
                    signal.pidfd_send_signal(proc._pidfd, signal.SIGKILL)  # type: ignore[attr-defined]
                except ProcessLookupError:
                    pass
                server_exited(proc, 15)
                reap_server(proc)
                raise RuntimeError(f"the server {proc.pid} did not record itself in {OWNED}")
            time.sleep(0.005)
    return proc


def record_launcher(out: Path) -> None:
    """The wrapper every server is started through, in OUT/server_launcher.txt: apart from the servers' recorded
    argv, which stays each server's own, and apart from the manifest, whose fields earlier runs pin."""
    out.mkdir(parents=True, exist_ok=True)
    (out / "server_launcher.txt").write_text(
        f"{Path(SERVER_LAUNCHER[0]).name} {' '.join(SERVER_LAUNCHER[1:3])} bench/pdeath_exec.py RUNNER_PID "
        f"[--record BENCH_OWNED] -- SERVER_ARGV\nsha256 {hashlib.sha256(PDEATH_EXEC.read_bytes()).hexdigest()}\n")


def server_exited(proc: subprocess.Popen, timeout: float = 0.0) -> bool:
    """Whether the server has exited, read from its pidfd without reaping it (waiting up to timeout s): its pid,
    and the session and group ids that are its pid, stay its own until `reap_server`."""
    if getattr(proc, "_reaped", False):
        return True
    fd = getattr(proc, "_pidfd", None)
    if fd is None:
        raise RuntimeError("a server not started by own_spawn: it has no pidfd")
    p = select.poll()
    p.register(fd, select.POLLIN)
    return bool(p.poll(max(0, int(timeout * 1000))))


def reap_server(proc: subprocess.Popen) -> int | None:
    """Reap an exited server, after ending what its group still holds (a child it forked holding a connection):
    until the reap the group's id is the exited leader's pid, which no other process can take. Its return code."""
    if getattr(proc, "_reaped", False):
        return proc.returncode
    # The group is ended only while its leader is this runner's own unreaped child: started with
    # start_new_session=True, so its pgid is its pid; exited (its pidfd readable) and not yet reaped (Popen's
    # returncode None), so the zombie still holds that pid, and POSIX does not reuse a process ID, which is also
    # the ID of a process group, while the group exists (POSIX.1-2017, Base Definitions 4.17, "Process ID Reuse").
    # After proc.wait() reaps it, killpg is never called: the pid, and with it the group ID, may then be another's.
    if not (server_exited(proc) and proc.returncode is None and getattr(proc, "_own_session", False)):
        raise RuntimeError("a group is ended only while its leader is an exited, unreaped child in a session of "
                           "its own")
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass
    rc = proc.wait()
    proc._reaped = True  # type: ignore[attr-defined]
    os.close(proc._pidfd)  # type: ignore[attr-defined]
    proc._pidfd = None  # type: ignore[attr-defined]
    return rc


def server_returncode(proc: subprocess.Popen) -> int | None:
    """The server's return code once it has exited (reaped then), else None."""
    return reap_server(proc) if server_exited(proc) else None


def _argv_int(cmd: list, flag: str) -> int | None:
    """The integer `flag` takes in `cmd`, or None when `flag` is absent.

    The LAST occurrence, because that is the one llama.cpp's parser keeps. The
    runner refuses an invocation that would put `--poll` in argv twice, so in
    practice there is one; reading the last anyway means this reports what the
    server used even if that refusal is ever removed.
    """
    if flag not in cmd:
        return None
    i = len(cmd) - 1 - cmd[::-1].index(flag)
    if i + 1 >= len(cmd):
        raise ValueError(f"{flag} is the last element of argv and has no value")
    return int(cmd[i + 1])


# what `_runtime_env` records: the OpenMP runtime's variables, and llama.cpp's
# and ggml's (Phase F's rule reads them), less the runner's own LLAMA_SERVER_BIN
RECORDED_ENV_PREFIXES = RUNTIME_ENV_PREFIXES + ("GGML_", "LLAMA_")
RECORDED_ENV_SKIP = ("LLAMA_SERVER_BIN",)


def _runtime_env(pid: int) -> dict:
    """The OpenMP runtime's, llama.cpp's and ggml's variables in the server's
    environment, as the kernel has it.

    Read from `/proc/<pid>/environ`, the environment the process was started
    with, rather than from the dict this runner passed: the record should say
    what the server was GIVEN, which is the same question `cpus_allowed` answers
    for the mask. `taskset` execs in place, so the pid is the server's. Only
    those prefixes are kept (RECORDED_ENV_PREFIXES, less the runner's own
    LLAMA_SERVER_BIN); the rest of an environment is noise and some of
    it is private. An unreadable environment is an `error`, never an empty
    dict, because empty is the value that means "none was set".
    """
    try:
        raw = Path(f"/proc/{pid}/environ").read_bytes()
    except OSError as e:
        return {"error": f"/proc/{pid}/environ unreadable: {e}"}
    out = {}
    for item in raw.split(b"\0"):
        k, sep, v = item.decode("utf-8", "replace").partition("=")
        if sep and k.startswith(RECORDED_ENV_PREFIXES) and k not in RECORDED_ENV_SKIP:
            out[k] = v
    return out


def _thread_times(pid: int) -> dict:
    """{tid: (name, cpu ticks so far, processor last run on)} for every thread.

    From `/proc/<pid>/task/<tid>/stat`: utime plus stime, fields 14 and 15, and
    the processor, field 39. The name is between the first `(` and the LAST `)`,
    because a thread name may itself contain either, so the fields are counted
    from after that. A thread that exits between the listing and the read is
    skipped; one whose line cannot be parsed is an error rather than a guess.
    """
    out = {}
    try:
        tids = sorted(int(t) for t in os.listdir(f"/proc/{pid}/task"))
    except OSError as e:
        raise RuntimeError(f"/proc/{pid}/task unreadable: {e}") from e
    for tid in tids:
        try:
            line = Path(f"/proc/{pid}/task/{tid}/stat").read_text(encoding="utf-8")
        except OSError:
            continue
        lp, rp = line.find("("), line.rfind(")")
        rest = line[rp + 2:].split()
        if lp < 0 or rp < lp or len(rest) < 37:
            raise RuntimeError(f"cannot parse /proc/{pid}/task/{tid}/stat")
        out[tid] = (line[lp + 1:rp], int(rest[11]) + int(rest[12]), int(rest[36]))
    return out


def _thread_cpu(before: dict, after: dict, pid: int) -> list:
    """What each server thread spent on a processor while the requests ran.

    This is the observation plan S's mechanism has never had: a worker that
    spins accrues processor time between graphs and one that sleeps does not,
    and the main thread is the one whose tid is the pid. Ticks are
    `SC_CLK_TCK` per second, recorded beside them.
    """
    rows = []
    for tid, (name, ticks, cpu) in sorted(after.items()):
        rows.append({"tid": tid, "name": name, "main": tid == pid,
                     "ticks": ticks - before.get(tid, (name, 0, cpu))[1],
                     "processor_last": cpu})
    return rows


def _cpus_allowed(pid: int) -> str | None:
    """`Cpus_allowed_list` from the kernel, so the mask is verified not assumed."""
    try:
        for line in Path(f"/proc/{pid}/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("Cpus_allowed_list:"):
                return line.split(":", 1)[1].strip()
    except OSError:
        return None
    return None


def gpu_mem_used_mib() -> int | None:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits",
             "-i", GPU],
            capture_output=True, text=True, timeout=10).stdout.strip().splitlines()
        return int(out[0].strip())
    except Exception:  # noqa: BLE001
        return None


def stop_server(proc: subprocess.Popen, baseline_mib: int | None = None,
                headroom_mib: int = 128, settle_timeout: float = 60.0,
                consecutive: int = 3) -> dict:
    """Kill the server AND wait for the driver to hand the memory back.

    Reaping the process is not the same as the CUDA context being torn down.
    The next arm's `-fit on` probe reads free device memory to choose its
    parameters, so starting it against a stale reading picks parameters that do
    not fit and the arm dies on its first decode. Run J's telemetry peaks at
    23946 MiB of 24576 with the DFlash drafter resident - 630 MiB of headroom,
    2.6 % of the card - and a 120 MiB allocation still failed in run K, so the
    true transient peak is higher than 5-second sampling can see. At that margin
    a late teardown is the difference between an arm running and an arm
    crashing.
    """
    # The server leads a session of its own, so its process group's id is its pid, and until `reap_server`
    # reaps it that pid is its own: the group is signalled by that id only while the leader is this runner's
    # unreaped child (a child it forked holds a connection there); the group's signal reaches the leader too. It
    # is watched through its pidfd and reaped by `reap_server` alone, never by a poll.
    if not getattr(proc, "_reaped", False):
        for sig, wait_s in ((signal.SIGTERM, 30), (signal.SIGKILL, 15)):
            if server_exited(proc):
                break
            # once: the leader is in its group, and llama-server reads a second SIGTERM as "terminating immediately"
            # (tools/server/server.cpp, std::_Exit(1)), so a signal sent to it twice ends it un-gracefully
            try:
                os.killpg(proc.pid, sig)
            except (ProcessLookupError, PermissionError):
                pass
            server_exited(proc, wait_s)
        if server_exited(proc):
            reap_server(proc)
    # Settled means THIS run gave its memory back, not that the card is idle.
    # The first version compared against an absolute 2048 MiB, so anything else
    # using the GPU - another project's server on a shared box - made every
    # arm-run report an unsettled teardown and fail the run. The comparison is
    # against what was in use before this server started.
    # The headroom was 2048 MiB, which is not a tolerance - it is most of the
    # margin the fitter works in. The docstring above says a 120 MiB allocation
    # was enough to kill the next arm, so the tolerance is now 128 MiB, and it
    # has to hold for `consecutive` readings in a row: one sample can catch the
    # driver mid-release and read low.
    ceiling = headroom_mib if baseline_mib is None else baseline_mib + headroom_mib
    t0 = time.perf_counter()
    ok = 0
    used = None
    readings = 0
    while time.perf_counter() - t0 < settle_timeout:
        used = gpu_mem_used_mib()
        readings += 1
        if used is None:
            # An unreadable card used to count as settled, which made the one
            # instrument this check depends on optional: a run with no telemetry
            # passed the same gate as a clean one. But "unreadable" has two
            # causes, and only one of them is a problem. If there was no reading
            # BEFORE the run either, this host has no nvidia-smi - CI, and the
            # harness's own end-to-end tests - and a guard about memory coming
            # back cannot apply where memory was never observable. If there WAS
            # a reading before and there is none now, the instrument died
            # mid-run and the teardown really is unverified.
            unverified = baseline_mib is not None
            return {"settled": not unverified, "mib_after": None,
                    "mib_before": baseline_mib, "ceiling_mib": ceiling,
                    "wait_s": round(time.perf_counter() - t0, 2),
                    "readable": False, "readings": readings,
                    "why": ("nvidia-smi answered before this arm-run and not "
                            "after, so the teardown is unverified") if unverified
                           else ("no GPU reading is available on this host at "
                                 "all, so there is no teardown to verify")}
        if used <= ceiling:
            ok += 1
            if ok >= consecutive:
                return {"settled": True, "mib_after": used, "mib_before": baseline_mib,
                        "ceiling_mib": ceiling, "consecutive": consecutive,
                        "readings": readings,
                        "wait_s": round(time.perf_counter() - t0, 2),
                        "readable": True}
        else:
            ok = 0
        time.sleep(1.0)
    print(f"    ! GPU still reports {used} MiB in use {settle_timeout:.0f}s after "
          f"the server was killed, against {baseline_mib} MiB before it started",
          flush=True)
    # Printing this and carrying on is what the first version did. The next arm
    # then sizes itself with `-fit on` against a stale free-memory reading, so
    # the failure lands on the *following* arm and looks like that arm's fault.
    # Recorded per arm-run and treated as a run-level failure below.
    return {"settled": False, "mib_after": used, "mib_before": baseline_mib,
            "ceiling_mib": ceiling, "readings": readings,
            "wait_s": round(time.perf_counter() - t0, 2), "readable": True}


class DriverGone(BaseException):
    """The driver named by BENCH_DRIVER_PID is gone. A BaseException, so that no
    `except Exception` around a request reads it as the server's crash."""


def check_driver() -> None:
    """Stop unless the driver BENCH_DRIVER_PID names exists and is not a zombie,
    as bench/prefill_replay.py's `check_driver` does. No-op when it is unset."""
    if DRIVER_PID is None:
        return
    try:
        os.kill(DRIVER_PID, 0)
        st = Path(f"/proc/{DRIVER_PID}/stat").read_text()
        gone = st[st.rindex(")") + 2] == "Z"          # exited, not yet reaped
    except ProcessLookupError:
        gone = True
    except (PermissionError, OSError, ValueError):
        gone = False
    if gone:
        raise DriverGone(f"the driver (pid {DRIVER_PID}) is gone")


def chat(system: str, user, *, hardcap: bool, timeout: float = REQUEST_TIMEOUT_DEFAULT,
         stream: bool = False, think: bool = True, slot: int | None = None, sampling: dict | None = None) -> dict:
    """`user` is a string for a single turn, or a list of message dicts for a
    real multi-turn exchange. The v1 set only ever used the first form, which is
    why its `multi_turn_1` / `multi_turn_2` tags are two independent single-turn
    requests (ERRATA C3). The extended set uses the second.

    Phase I (BENCH_STREAM=on): every request asks for `timings_per_token`, and a
    streamed one (`stream`) for the stream and its usage, read by `chat_stream`;
    the non-streamed arm's body is the streamed one's with `stream` false and no
    `stream_options`; Phase J's (J_LONG) is Phase G's, with no `timings_per_token`.
    Without BENCH_STREAM the body is every earlier run's.

    Phase P (BENCH_P_RUN=on): `think` False sends `chat_template_kwargs {"enable_thinking": false}`
    (a `-think0` arm's request), and `slot` names the slot the request is sent to (`id_slot`, the
    worker's at N in flight); both are refused outside Phase P.

    Phase Q (BENCH_Q_RUN=on): `sampling`, the arm's fields (`q_sampling`), replaces the body's temperature and
    seed and adds top_k, top_p and min_p at temperature 1.0; every Phase Q request names it, the warm-up's
    too, and it is refused outside Phase Q."""
    turns = user if isinstance(user, list) else [{"role": "user", "content": user}]
    body = {
        "model": "retest",
        "messages": [{"role": "system", "content": system}] + turns,
        "max_tokens": MAX_TOKENS,
        "temperature": 0.0,
        "seed": 42,
        "stream": False,
    }
    if stream and not STREAM:
        raise ValueError("a streamed request is Phase I's (BENCH_STREAM=on)")
    if STREAM:
        if stream:
            body["stream"] = True
            body["stream_options"] = {"include_usage": True}
        # Phase J's request that is not streamed sends Phase G's body unchanged
        if stream or not J_LONG:
            body["timings_per_token"] = True
    # token ids arrive through logprobs on this endpoint - see module docstring.
    # At a274a3948 a request with logprobs makes the server rank the whole
    # vocabulary for every generated token, inside predicted_ms, so a timed run
    # can turn it off and compare the generated text instead.
    if LOGPROBS:
        body["logprobs"] = True
    if CACHE_PROMPT != "default":
        body["cache_prompt"] = CACHE_PROMPT == "on"
    if THINK == "off":
        body["chat_template_kwargs"] = {"enable_thinking": False}
    if not think:
        if not P_RUN:
            raise ValueError("thinking off per request is Phase P's (BENCH_P_RUN=on)")
        body["chat_template_kwargs"] = {"enable_thinking": False}
    if slot is not None:
        if not P_RUN:
            raise ValueError("a request's slot is Phase P's (BENCH_P_RUN=on)")
        body["id_slot"] = slot
    if sampling is not None:
        if not Q_RUN:
            raise ValueError("a request's own sampling is Phase Q's (BENCH_Q_RUN=on)")
        body.update(sampling)
    elif Q_RUN:
        raise ValueError("a Phase Q request names its arm's sampling (q_sampling)")
    if IGNORE_EOS or hardcap:
        # Force this request to generate exactly MAX_TOKENS.
        #
        # `IGNORE_EOS` does it for the whole run; `hardcap` does it for one arm,
        # so a freerun arm and a hard-cap arm can be measured side by side.
        #
        # With thinking on, every request hits the cap anyway and the arms are
        # length-matched for free. With thinking off they are not: speculation
        # is not output-preserving on this build (ERRATA A11), so the arms stop
        # at different points, and 34 of 60 arm/prompt pairs in run R differ in
        # length - one prompt by 38 %, another by 48 % in the other direction.
        # Pooled throughput then compares arms that did different amounts of
        # work. This is RETEST_TODO P1-3's "force ignore_eos + a hard cap".
        body["ignore_eos"] = True
    if stream:
        return chat_stream(body, timeout)
    req = urllib.request.Request(
        f"http://127.0.0.1:{PORT}/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"})
    # the driver first: a request is never sent for a driver that is gone
    check_driver()
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data = json.loads(r.read())
    wall_ms = (time.perf_counter() - t0) * 1000
    t = data.get("timings", {}) or {}
    ch = data["choices"][0]
    msg = ch.get("message", {}) or {}
    lp = (ch.get("logprobs") or {}).get("content") or []
    reasoning = msg.get("reasoning_content", "") or ""
    content = msg.get("content", "") or ""
    return {
        "wall_ms": wall_ms,
        # the request's own window on the process clock. Two requests overlap
        # iff their windows do, which is how max_in_flight below is derived
        # instead of trusted.
        "t_start": t0,
        "t_end": t0 + wall_ms / 1000.0,
        "finish_reason": ch.get("finish_reason"),
        "usage": data.get("usage", {}),
        "timings": t,
        "predicted_ms": t.get("predicted_ms", 0),
        "predicted_n": t.get("predicted_n", 0),
        # llama.cpp's own field divides n-1 tokens by the time for n. It is
        # kept under its own name because every published figure is a mean of
        # it, and the canonical rate is recorded beside it so future analysis
        # does not have to choose between an upstream quirk and a silent
        # re-baselining. On this data the gap is 0.33 % at a 300-token cap and
        # 0.90 to 1.57 % on the thinking-off freerun arms, and it is nearly the
        # same for every arm within a run, so arm-vs-baseline ratios barely
        # move while absolute rates do.
        "upstream_reported_predicted_per_second": t.get("predicted_per_second", 0),
        "predicted_per_second": t.get("predicted_per_second", 0),
        "request_tok_s": (1000.0 * t["predicted_n"] / t["predicted_ms"]
                          if t.get("predicted_ms") and t.get("predicted_n") else 0),
        "draft_n": t.get("draft_n", 0),
        "draft_n_accepted": t.get("draft_n_accepted", 0),
        # full text, both channels - the audit found Exp 2 unauditable
        # precisely because these were discarded (ERRATA D3)
        "content": content,
        "reasoning_content": reasoning,
        # measured, not assumed: v1/v2/v3 all believed thinking was off when it
        # was not (ERRATA A5, D2). An empty reasoning channel is the evidence.
        "thinking_suppressed": len(reasoning) == 0,
        "n_reasoning_chars": len(reasoning),
        "n_content_chars": len(content),
        "tokens": [x.get("id") for x in lp] if LOGPROBS else None,
    }


class StreamBroken(Exception):
    """Phase I: a streamed request not answered, its stream ended by an error
    event, a status other than 200, or a connection that closed or failed before
    `data: [DONE]`. `partial` is the row of what was read; `reached` whether a
    status line came back at all (a server already dying sends none)."""

    def __init__(self, why: str, partial: dict, reached: bool = True):
        super().__init__(why)
        self.partial = partial
        self.reached = reached


DONE_LINES = ("data: [DONE]", "data:[DONE]")


def chat_stream(body: dict, timeout: float) -> dict:
    """Phase I's streamed request (bench/I_HARNESS.md, items 4 and 5): answered at
    `data: [DONE]`, after which nothing more is read. Before each read the
    socket's timeout is what is left of `timeout`, so a request unanswered
    within it raises TimeoutError however many pings arrived; an error event, a
    status other than 200, or a connection that closes or fails first raises
    StreamBroken. Each line's receive time is taken as it is read, in ms since
    the request was sent."""
    raw = json.dumps(body).encode("utf-8")
    # the driver first: a request is never sent for a driver that is gone
    check_driver()
    t0 = time.perf_counter()
    deadline = t0 + timeout
    lines: list[tuple[str, float]] = []
    why = None
    reached = False
    conn = http.client.HTTPConnection("127.0.0.1", PORT, timeout=timeout)
    try:
        try:
            conn.request("POST", "/v1/chat/completions", body=raw, headers={"Content-Type": "application/json"})
            resp = conn.getresponse()
            reached = True
            if resp.status != 200:
                why = f"HTTP {resp.status}: {resp.read(4096).decode('utf-8', errors='replace')[:400]}"
            while why is None:
                left = deadline - time.perf_counter()
                if left <= 0:
                    raise TimeoutError(f"no data: [DONE] within {timeout} s")
                if conn.sock is not None:
                    conn.sock.settimeout(left)
                got = resp.readline()
                t = round((time.perf_counter() - t0) * 1000.0, 3)
                if not got:
                    why = "the connection closed before data: [DONE]"
                    break
                line = got.decode("utf-8", errors="replace").rstrip("\r\n")
                lines.append((line, t))
                if line in DONE_LINES:
                    break
        except TimeoutError:
            raise
        except (OSError, http.client.HTTPException) as e:
            why = f"{type(e).__name__}: {e}"
    finally:
        conn.close()
    wall_ms = (time.perf_counter() - t0) * 1000
    rec = I_STREAM.read(lines)
    row = stream_row(rec, t0, wall_ms)
    if N_BUILD and not LOAD_PILOT:
        # Phase N: the receive times of the last reasoning chunk and of the first answer chunk
        row["stream"].update(I_STREAM.channel_times(I_STREAM.read_events(lines)))
    # an error event ends the stream, and says why it ended
    if rec["error"] is not None:
        why = f"an error event: {json.dumps(rec['error'])[:400]}"
    if why is not None or not rec["answered"]:
        why = why or "not answered"
        row["stream"]["error"] = why
        row["stream_ok"] = False
        raise StreamBroken(why, row, reached)
    return row


def stream_row(rec: dict, t0: float, wall_ms: float) -> dict:
    """The row a streamed request records: `chat`'s fields from the final
    timings and usage (so the whole-response rate is Phase H's), and the stream."""
    t = (rec["closing"] or {}).get("timings") or {}
    reasoning, content = rec["reasoning_content"], rec["content"]
    return {
        "wall_ms": wall_ms, "t_start": t0, "t_end": t0 + wall_ms / 1000.0,
        "finish_reason": rec["closing"].get("finish_reason"),
        "usage": rec["closing"].get("usage") or {},
        "timings": t,
        "predicted_ms": t.get("predicted_ms", 0),
        "predicted_n": t.get("predicted_n", 0),
        "upstream_reported_predicted_per_second": t.get("predicted_per_second", 0),
        "predicted_per_second": t.get("predicted_per_second", 0),
        "request_tok_s": (1000.0 * t["predicted_n"] / t["predicted_ms"]
                          if t.get("predicted_ms") and t.get("predicted_n") else 0),
        "draft_n": t.get("draft_n", 0),
        "draft_n_accepted": t.get("draft_n_accepted", 0),
        "content": content,
        "reasoning_content": reasoning,
        "thinking_suppressed": len(reasoning) == 0,
        "n_reasoning_chars": len(reasoning),
        "n_content_chars": len(content),
        "tokens": None,
        "streamed": True,
        "stream_ok": rec["answered"] and not rec["problems"],
        "stream": {k: rec[k] for k in ("answered", "error", "problems", "chunks_timed", "chunks_untimed", "pings",
                                        "role_chunk", "tokens_without_chunk", "closing", "steps", "windows")},
    }


class LogParts:
    """Phase I: the `new prompt` lines a server's log holds so far, read on from where the
    last count stopped (whole lines only). Counted before each request is sent, it says
    which part of the log is that request's, if any: a request answered with an HTTP error
    before its `new prompt` line has none, and pairing by position would give it the next
    request's."""

    def __init__(self, path: Path):
        self.path, self.off, self.n, self.tail = path, 0, 0, b""

    def count(self) -> int:
        try:
            with open(self.path, "rb") as f:
                f.seek(self.off)
                data = f.read()
        except OSError:
            return self.n
        self.off += len(data)
        lines = (self.tail + data).split(b"\n")
        self.tail = lines.pop()
        self.n += sum(1 for x in lines if G_NEW_PROMPT.search(x.decode("utf-8", errors="replace")))
        return self.n


def prev_stream_broken(inst_rows: list[dict]) -> bool:
    """Phase I: whether the last request this server took was streamed and not
    answered (its stream broke)."""
    prev = inst_rows[-1] if inst_rows else None
    return bool(STREAM and prev is not None and prev.get("streamed")
                and not (prev.get("stream") or {}).get("answered"))


def stream_server_gone(proc: subprocess.Popen) -> bool:
    """After a broken stream: whether its server exits within BENCH_STREAM_EXIT_WAIT_S
    (a server that crashed closes the connection as it dies, and may be reaped a
    moment later)."""
    return server_exited(proc, STREAM_EXIT_WAIT_S)


def record_json(rec) -> str:
    """A record as JSON with indent 2, every run's form; under BENCH_STREAM=on each
    `steps` list on one line, which indent 2 would spread over seven lines a step."""
    if not STREAM:
        return json.dumps(rec, indent=2, ensure_ascii=False)
    flat: list[str] = []

    def walk(x):
        if isinstance(x, dict):
            out = {}
            for k, v in x.items():
                if k == "steps" and isinstance(v, list):
                    flat.append(json.dumps(v, separators=(",", ":")))
                    out[k] = f"@@steps{len(flat) - 1}@@"
                else:
                    out[k] = walk(v)
            return out
        if isinstance(x, list):
            return [walk(v) for v in x]
        return x
    text = json.dumps(walk(rec), indent=2, ensure_ascii=False)
    return re.sub(r'"@@steps(\d+)@@"', lambda m: flat[int(m.group(1))], text)


# ----------------------------------------------------------------- main ----

def _report(arm: str, rep: int, r: dict) -> None:
    think = "" if r["thinking_suppressed"] else "  THINKING"
    if LOAD_PILOT:
        print(f"    [{arm} rep{rep} {r['tag']:13s}] {r['predicted_n']:>4d}tok "
              f"{r.get('finish_reason')} drafted {r.get('drafted_any')}{think}", flush=True)
        return
    acc = (f"  counted-draft {r['draft_n_accepted']}/{r['draft_n']}"
           if r["draft_n"] else "")
    print(f"    [{arm} rep{rep} {r['tag']:13s}] {r['predicted_n']:>4d}tok "
          f"@ {r['predicted_per_second']:6.1f} tok/s{acc}{think}", flush=True)


# Phase F's load pilot: the CUDA backend's debug lines it counts per request, at
# -lv 5 with GGML_CUDA_GRAPH_DEBUG=1 (ggml/src/ggml-cuda/ggml-cuda.cu:3555-3569,
# 3238-3240, 3119 and 3519, and 3145 for a graph launched as captured)
GRAPH_LINES = {"warmup_complete": "CUDA graph warmup complete", "warmup_reset": "CUDA graph warmup reset",
               "update_failed": "CUDA graph update failed", "disabling": "disabling CUDA graphs",
               "graph_id_reused": "CUDA Graph id "}
# what a load-pilot row keeps: counts and how the request ended, nothing timed
LOAD_PILOT_ROW = ("tag", "finish_reason", "predicted_n", "thinking_suppressed",
                  "n_reasoning_chars", "n_content_chars",
                  # Phase E's positive control: tokens drafted and accepted, and the
                  # server's statistics for the request (`log_request_counts`), counts
                  "draft_n", "draft_n_accepted", "log_draft_calls", "log_gen_drafts", "log_drafted",
                  "log_accept_calls", "log_accepted",
                  # Phase F's: the target's `graphs reused` after the request and its
                  # difference from the line before, and the CUDA graph debug lines and
                  # the trace's lines (`log_graph_counts`), counts
                  "log_graphs_reused", "log_graphs_reused_delta", *(f"log_{k}" for k in GRAPH_LINES),
                  "log_trace_lines")


def load_pilot_row(r: dict) -> dict:
    out = {k: r.get(k) for k in LOAD_PILOT_ROW}
    out["drafted_any"] = bool(r.get("draft_n"))
    return out


# where a server log stops being startup: the first request's sampler
FIRST_REQUEST = re.compile(r"launch_slot_|init_sampler")
# lines that time a request, removed from a pilot's log; at -lv 5 (Phase F's
# pilot) also the debug lines that hold a response's body or a slot's settings
# as JSON (tools/server/server-http.cpp:74, server-context.cpp:2013), whose
# `timings` give its decode rate
TIMING_LINE = re.compile(r"print_timing|eval time|tokens per second|draft acceptance|acc per pos"
                         r"|\"timings\"|_ms\"\s*:|per_second")
# the elapsed-time stamp the server's log puts before every line
LINE_STAMP = re.compile(r"^\d+(?:\.\d+)+ ")
# timing fields inside lines that are kept: the statistics line's draft timer,
# wherever it appears, and after the first request any figure in milliseconds or
# microseconds (`init sampler, took 0.01 ms`); before it they time only the load
STATS_TIMER = re.compile(r", dur\(b,g,a\) = [^\n]*? ms\b")
TIMING_FIELD = re.compile(r" \d+(?:\.\d+)? ?(?:ms|us)\b")


# the speculative statistics line's counts: draft calls (b, g, a), drafts
# generated and accepted, tokens drafted and accepted (common/speculative.cpp:3749)
STATS_COUNTS = re.compile(r"statistics\s+[A-Za-z0-9_-]+: #calls\(b,g,a\) =\s*(\d+)\s+(\d+)\s+(\d+), "
                          r"#gen drafts =\s*(\d+), #acc drafts =\s*(\d+), #gen tokens =\s*(\d+), "
                          r"#acc tokens =\s*(\d+)")


def log_request_counts(text: str, n_rows: int, n_warm: int) -> list[dict] | None:
    """Per measured request, the server's speculative counts for it (Phase E's
    load pilot): the statistics line printed after it minus the one before.

    The server prints the cumulative line after every request, the warm-up's
    `n_warm` first. g counts every draft call; a, an accept call, only a call
    whose draft was not empty (Phase E, "Steps"). None when the lines do not
    pair with the requests.
    """
    lines = [tuple(int(m.group(k)) for k in (2, 3, 4, 6, 7)) for m in STATS_COUNTS.finditer(text)]
    if n_warm < 1 or len(lines) != n_rows + n_warm:
        return None
    out = []
    for prev, cur in zip(lines[n_warm - 1:], lines[n_warm:]):
        g, a, drafts, drafted, accepted = (y - x for x, y in zip(prev, cur))
        out.append({"log_draft_calls": g, "log_accept_calls": a, "log_gen_drafts": drafts,
                    "log_drafted": drafted, "log_accepted": accepted})
    return out


# the target context's count of decodes whose llama graph was reused, printed
# after every request (tools/server/server-context.cpp:806-808), not reset while
# the server runs
GRAPHS_REUSED = re.compile(r"print_timing: id\s+\d+ \| task\s+-?\d+ \|\s+graphs reused =\s+(\d+)")
# LLAMA_TRACE's line for a verified draft (server-context.cpp:4944-4946, 4971-4972),
# to the line's end: at -lv 5 the debug line `accepted %d/%d draft tokens, new
# n_tokens = %d` (5036) follows every verified draft too
TRACE_LINE = re.compile(r"\| accepted\s+(\d+)/\s*(\d+) draft tokens(?: \(restore checkpoint\))?\s*$")
# llama's warning when LLAMA_GRAPH_REUSE_DISABLE is set (src/llama-context.cpp:381)
REUSE_DISABLED = "graph reuse disabled"


def log_graph_counts(text: str, n_rows: int, n_warm: int):
    """Per measured request, Phase F's counts from the server log, and the log's own.

    A request's lines end at the `graphs reused` line printed after it, and
    start after the one before (the warm-up's `n_warm` first). Per request:
    `graphs reused` after it and its difference from the line before; the
    CUDA graph debug lines (GRAPH_LINES) and the trace's lines, one a verified
    draft. For the log: the warm-ups' `graphs reused`, each graph line's count
    over the whole log, startup and warm-up included, and its lines that say
    llama's graph reuse is off and that the trace is on. None when the
    `graphs reused` lines do not pair with the requests.
    """
    lines = text.splitlines()
    at = [(i, int(m.group(1))) for i, x in enumerate(lines) for m in [GRAPHS_REUSED.search(x)] if m]
    if n_warm < 1 or len(at) != n_rows + n_warm:
        return None
    rows = []
    for (i0, v0), (i1, v1) in zip(at[n_warm - 1:], at[n_warm:]):
        seg = lines[i0 + 1:i1]
        rows.append({"log_graphs_reused": v1, "log_graphs_reused_delta": v1 - v0,
                     **{f"log_{k}": sum(p in x for x in seg) for k, p in GRAPH_LINES.items()},
                     "log_trace_lines": sum(bool(TRACE_LINE.search(x)) for x in seg)})
    facts = {"graphs_reused_warmup": [v for _, v in at[:n_warm]],
             "whole_log": {k: sum(p in x for x in lines) for k, p in GRAPH_LINES.items()},
             "reuse_disabled_lines": sum(REUSE_DISABLED in x for x in lines),
             "trace_on_lines": sum("LLAMA_TRACE = 1" in x for x in lines)}
    return rows, facts


def scrub_pilot_log(path: Path) -> int:
    """Make a load pilot's server log hold nothing a decode rate could come from.

    Nothing is cut: the startup part, up to the first request, stays as it is,
    and so does every later line, errors, warnings, a crash's backtrace and the
    speculation lines, the `statistics <type>:` lines among them, except three
    things. Lines that time a request (TIMING_LINE) are removed, though not the
    one that carries `graphs reused`, a count (Phase F keeps it, and drops the
    timings beside it); the later
    lines lose their elapsed-time stamp, which between a request's first and
    last line would time it; and timing fields inside them are removed: the
    statistics line's draft timer everywhere (STATS_TIMER), other figures in
    milliseconds after the first request (TIMING_FIELD). Returns the number of
    lines removed.
    """
    lines = path.read_text(errors="replace").splitlines(keepends=True)
    first = next((i for i, x in enumerate(lines) if FIRST_REQUEST.search(x)), len(lines))
    kept = [STATS_TIMER.sub("", x) for x in lines[:first]]
    later = [TIMING_FIELD.sub(" (time removed)", STATS_TIMER.sub("", LINE_STAMP.sub("", x)))
             for x in lines[first:] if not TIMING_LINE.search(x) or GRAPHS_REUSED.search(x)]
    path.write_text("".join(kept + later)
                    + "[scrubbed by the load pilot: request timings and line stamps removed]\n")
    return len(lines) - len(kept) - len(later)


# What a load-pilot arm-run record may keep: identity, placement, memory, the
# log's facts, counts, and minutes. Anything else, and every field that times a
# request, a thread or the server's start (ready_s, wall_s, server_threads,
# wall_clock, aggregate), is left out.
LOAD_PILOT_KEEP = ("arm", "repeat", "server_pid", "argv", "cpus_requested", "cpus_allowed",
                   "threads", "poll", "poll_batch", "cpu_strict", "server_env", "server_identity",
                   "server_lib_sha256", "server_mapped", "server_loaded_commit", "concurrency",
                   "ctx", "gpu_before", "gpu_after", "vram_temp_before", "vram_temp_after",
                   "server_log", "server_log_facts", "server_log_lines_scrubbed", "crashed",
                   "rows", "teardown", "load_pilot", "max_client_requests_in_flight", "log_graph_facts")
LOAD_PILOT_TEARDOWN = ("settled", "mib_after", "mib_before", "ceiling_mib", "readable")


def load_pilot_record(res: dict) -> dict:
    """The record a load pilot keeps: LOAD_PILOT_KEEP's fields, times in minutes."""
    out = {k: res[k] for k in LOAD_PILOT_KEEP if k in res}
    out["rows"] = [load_pilot_row(r) if set(r) - set(LOAD_PILOT_ROW) - {"drafted_any"} else r
                   for r in res.get("rows") or []]
    if isinstance(res.get("teardown"), dict):
        out["teardown"] = {k: res["teardown"][k] for k in LOAD_PILOT_TEARDOWN if k in res["teardown"]}
    lp = res.get("load_pilot") or {}
    # not the sampler's count of half-second samples: it times the arm-run
    out["load_pilot"] = {"peak_mib": lp.get("peak_mib"),
                         "arm_run_min": round(lp["arm_run_s"] / 60) if lp.get("arm_run_s") is not None else None}
    return out


def run_crash_gate(arm: str, rep: int) -> dict:
    """BENCH_CRASH_GATE after a crash; anything but exit 0 is a failure."""
    gf = OUT / f"crash_gate_{arm}__rep{rep}.txt"
    try:
        gp = subprocess.run(CRASH_GATE, capture_output=True, text=True, timeout=120)
        rc, err, text = gp.returncode, None, gp.stdout + gp.stderr
    except Exception as e:                                        # noqa: BLE001
        rc, err, text = -1, f"{type(e).__name__}: {e}", ""
    gf.write_text(text + (f"error {err}\n" if err else f"exit {rc}\n"))
    print(f"    [{arm} rep{rep} {'CRASH GATE':13s}] {' '.join(CRASH_GATE)}: "
          f"{err or 'exit ' + str(rc)}", flush=True)
    return {"argv": CRASH_GATE, "returncode": rc, "error": err, "output": gf.name}


def _quiet_thread() -> None:
    """Block TERM and INT in the calling thread, which is never the main one."""
    signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGINT, signal.SIGTERM})


def _pool(n: int) -> cf.ThreadPoolExecutor:
    """A pool whose workers never take TERM or INT (see `_quiet_thread`)."""
    return cf.ThreadPoolExecutor(max_workers=n, initializer=_quiet_thread)


class PeakMemory:
    """The highest `memory.used` nvidia-smi reports while it runs, every 0.5 s."""

    def __init__(self):
        self.peak, self.samples = None, 0
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        # The main thread blocks TERM and INT while it stops the server; a
        # thread that left them open would be the one the kernel delivers them
        # to, and Python would still raise in the main thread inside that block.
        _quiet_thread()
        while not self._stop.is_set():
            v = gpu_mem_used_mib()
            if v is not None:
                self.samples += 1
                self.peak = v if self.peak is None else max(self.peak, v)
            self._stop.wait(0.5)

    def start(self):
        self._t.start()
        return self

    def stop(self) -> dict:
        self._stop.set()
        self._t.join(timeout=30)
        return {"peak_mib": self.peak, "samples": self.samples}


def run_prompt_set(arm: str, rep: int,
                   proc: subprocess.Popen) -> tuple[list[dict], dict | None, float]:
    """Issue the prompt set and return (rows, crashed, wall_s).

    CONCURRENCY is the number of requests in flight, and that is the entire
    point of the concurrency arm. An earlier revision of this file documented
    concurrent dispatch in its env block but issued the prompts one at a time,
    so `--parallel 4` allocated four slots and three of them sat idle. The
    signature was unmistakable once measured: the c=4 arm-runs took 44 s and
    118 s against c=1's 44 s and 116 s. Identical wall-clock at four times the
    nominal batch width is what a batch size of one looks like.

    wall_s is measured at every level, c=1 included, so a batched arm and a
    sequential one can be compared on the same denominator instead of the
    analysis having to reconstruct one from sum(wall_ms).
    """
    rows: list[dict] = []
    crashed: dict | None = None
    t0 = time.perf_counter()
    hardcap = arm_is_hardcap(arm)
    # the arm's own level when its name carries one, else BENCH_CONCURRENCY
    n_flight = arm_concurrency(arm)

    if n_flight == 1:
        for tag, sysmsg, usermsg in PROMPTS:
            try:
                r = chat(sysmsg, usermsg, hardcap=hardcap)
            except Exception as e:  # noqa: BLE001
                # A server death is a finding, not a harness failure: record
                # where it happened and move on to the next arm.
                crashed = {"tag": tag, "error": f"{type(e).__name__}: {e}",
                           "returncode": server_returncode(proc)}
                print(f"    [{arm} rep{rep} {tag:13s}] SERVER DIED: "
                      f"{type(e).__name__}", flush=True)
                break
            r["tag"] = tag
            if LOAD_PILOT:
                r = load_pilot_row(r)
            rows.append(r)
            _report(arm, rep, r)
        return rows, crashed, time.perf_counter() - t0

    # Every prompt is submitted up front; the pool holds n_flight of them in
    # flight. Results are re-ordered to the prompt list afterwards so row order
    # matches the sequential path and repeats stay comparable.
    got: dict[str, dict] = {}
    # Not a `with` block: leaving one waits for every queued request, so a TERM
    # during a -c<N> arm-run would reach run_arm's `finally` (the server's stop)
    # only after all forty were answered, and the driver kills the runner first.
    # On any exception the queue is dropped and the call returns at once.
    pool = _pool(n_flight)
    try:
        # `hardcap` HAS to be passed here. It was not, and `chat()` defaulted it
        # to False, so at CONCURRENCY > 1 every `*-cap` arm sent no
        # `ignore_eos` and ran freerun while the manifest recorded it as a
        # hard-cap arm - silent treatment corruption, not a metadata slip. The
        # parallel warm-up below passed it correctly, so warm-up and
        # measurement were not even the same treatment. `chat()` now takes it
        # keyword-only with no default, so the next omission is a TypeError.
        fut = {pool.submit(chat, sysmsg, usermsg, hardcap=hardcap): tag
               for tag, sysmsg, usermsg in PROMPTS}
        for f in cf.as_completed(fut):
            tag = fut[f]
            try:
                r = f.result()
            except Exception as e:  # noqa: BLE001
                # Keep the FIRST failure: once the server is gone the rest of
                # the batch fails for the same reason and would bury it.
                if crashed is None:
                    crashed = {"tag": tag, "error": f"{type(e).__name__}: {e}",
                               "returncode": server_returncode(proc)}
                print(f"    [{arm} rep{rep} {tag:13s}] REQUEST FAILED: "
                      f"{type(e).__name__}", flush=True)
                continue
            r["tag"] = tag
            if LOAD_PILOT:
                r = load_pilot_row(r)
            got[tag] = r
            _report(arm, rep, r)
    except BaseException:
        pool.shutdown(wait=False, cancel_futures=True)
        raise
    pool.shutdown(wait=True)
    wall_s = time.perf_counter() - t0
    rows = [got[tag] for tag, _, _ in PROMPTS if tag in got]
    return rows, crashed, wall_s


def max_client_requests_in_flight(rows: list[dict]) -> int:
    """Largest number of CLIENT requests outstanding at any instant.

    This is not the server's decode batch width and must never be reported as
    one. It is computed from when the client sent each request and when it
    received the complete response, so a server that processes every request
    strictly serially still shows all of their HTTP windows overlapping while
    the later ones sit in its queue. An earlier version of this file called it
    `max_in_flight` and described it as reading the batch width "back out of
    the timestamps", which it cannot do.

    What it does establish is the negative case: if this is 1 while N were
    requested, the client never had more than one request outstanding and the
    run measures nothing about concurrency. That is the failure it was written
    to catch, and it remains valid for that.

    Measuring the achieved batch width needs server-side instrumentation of
    active sequences and batch/ubatch token counts per decode.
    """
    events = []
    for r in rows:
        if "t_start" in r and "t_end" in r:
            events.append((r["t_start"], 1))
            events.append((r["t_end"], -1))
    if not events:
        return 0
    # ends before starts at an identical timestamp, so a handover is not
    # miscounted as an overlap
    events.sort(key=lambda e: (e[0], e[1]))
    cur = peak = 0
    for _, d in events:
        cur += d
        peak = max(peak, cur)
    return peak


def aggregate_rate(rows: list[dict]) -> dict:
    """Generated tokens over the wall time from the first request sent to the last response.

    Phase D's measure at four requests in flight, where a request's own rate is
    not the system's, and recorded at every level so both share a definition.
    The window is the rows' own: the earliest `t_start` (taken just before the
    request is sent) to the latest `t_end` (the response read). Only answered
    requests have rows, so a crashed arm-run's aggregate covers what it answered.
    """
    timed = [r for r in rows if isinstance(r.get("t_start"), (int, float))
             and isinstance(r.get("t_end"), (int, float))]
    if not timed:
        return {"requests": 0, "tokens": 0, "first_sent": None, "last_response": None,
                "wall_s": None, "tok_s": None}
    t0 = min(r["t_start"] for r in timed)
    t1 = max(r["t_end"] for r in timed)
    n = sum(int(r.get("predicted_n") or 0) for r in timed)
    return {"requests": len(timed), "tokens": n, "first_sent": t0, "last_response": t1,
            "wall_s": t1 - t0, "tok_s": n / (t1 - t0) if t1 > t0 else None}


# What the server's own log says about speculation and slots, read once the
# server is stopped and the file is closed. At `-lv 4`, at a274a3948:
#   common/speculative.cpp
#       each implementation's constructor prints `adding speculative
#       implementation '<type>'` and then its parameters as `- key=value, ...`
#       lines (draft-simple :246, draft-mtp :1983, ngram-map-k/-k4v :2517,
#       ngram-mod :2588, ngram-cache :2757). draft-simple prints them BEFORE its
#       vocabulary check (:285), which throws, so they alone show no start.
#       :3749 `statistics <type>: #calls(b,g,a) = ...`, printed by
#       `common_speculative_print_stats` (:3715) after every request, the
#       warm-up included, once for each implementation of the server's
#       initialised context, and not at all when that context is null (:3716).
#       It is the one line that names the type and exists only if the type
#       started, so it is what the gate reads.
#   tools/server/server-context.cpp
#       :1519 `initializing, n_slots = N, n_ctx_slot = M, kv_unified = '...'`
#       :1532 `failed to initialize speculative decoding context: <why>`, after
#             which the server carries on without speculation (:1543-1549)
#       :1544 `speculative decoding context initialized`, which names no type
#       :1511 `speculative decoding not supported by this context`
SPEC_ADDING = re.compile(r"adding speculative implementation '([A-Za-z0-9_-]+)'")
SPEC_STATS = re.compile(r"statistics\s+([A-Za-z0-9_-]+): #calls\(b,g,a\)")
SPEC_PARAMS = re.compile(r"spec common_specu: - ([a-z_]+=[^\n]*)")
SPEC_INITIALIZED = "speculative decoding context initialized"
SPEC_FAILED = re.compile(r"failed to initialize speculative decoding context: ([^\n]*)")
SPEC_UNSUPPORTED = "speculative decoding not supported by this context"
SLOTS_LINE = re.compile(r"initializing, n_slots = (\d+), n_ctx_slot = (\d+)")


def _spec_params(text: str) -> dict:
    """The `- key=value, ...` lines an implementation's constructor prints.

    The values the server ran with, which for the n-gram types include defaults
    argv does not show and a build may change (ngram-cache's draft length is a
    constant, `create_state_ngram_cache`, common/speculative.cpp:2906).
    """
    out: dict = {}
    for line in SPEC_PARAMS.findall(text):
        for part in line.split(", "):
            k, sep, v = part.partition("=")
            if sep and re.fullmatch(r"[a-z_]+", k):
                out[k] = v.strip()
    return out


def server_log_facts(text: str, spec_type: str | None) -> dict:
    """Whether the speculative type an arm was given started, and the slot layout.

    `spec_started` needs a `statistics <type>:` line for exactly the given type
    and no other, the `adding` line for it alone, the context initialised, and
    no failure or refusal. A baseline is given no type, and for it `spec_lines`
    says whether any speculative line appeared.
    """
    added = SPEC_ADDING.findall(text)
    stats_types = sorted(set(SPEC_STATS.findall(text)))
    initialized = SPEC_INITIALIZED in text
    failed = SPEC_FAILED.search(text)
    unsupported = SPEC_UNSUPPORTED in text
    slots = SLOTS_LINE.findall(text)
    return {
        "spec_type_given": spec_type,
        "spec_types_added": added,
        "spec_stats_types": stats_types,
        "spec_params": _spec_params(text),
        "spec_context_initialized": initialized,
        "spec_init_error": failed.group(1).strip() if failed else None,
        "spec_unsupported": unsupported,
        "spec_started": (spec_type is not None and stats_types == [spec_type]
                         and added == [spec_type] and initialized
                         and failed is None and not unsupported),
        "spec_lines": bool(added or stats_types or initialized or failed),
        # one `initializing` line per server; more than one is not this server
        "n_slots": int(slots[0][0]) if len(slots) == 1 else None,
        "n_ctx_slot": int(slots[0][1]) if len(slots) == 1 else None,
        # Phase N: whether the server trimmed its draft vocabulary (BENCH_D2T_LOG's line)
        **({"d2t_trim": D2T_LOG in text} if D2T_LOG else {}),
    }


def log_facts_of(res: dict) -> dict:
    """`server_log_facts` for an arm-run record, from its log under OUT."""
    lp = OUT / str(res.get("server_log") or "")
    text = lp.read_text(errors="replace") if res.get("server_log") and lp.is_file() else ""
    out = server_log_facts(text, arm_spec_check(str(res.get("arm"))))
    out["spec_type_of_arm"] = arm_spec_type(str(res.get("arm")))
    out["log_read"] = bool(text)
    return out


def log_problems(res: dict) -> list[str]:
    """What an uncrashed arm-run's own log and windows say against its name.

    A speculative arm whose type did not start ran without speculation, and the
    server says so only in its log. A `-c<N>` arm must have had N slots of
    BENCH_CTX each and N requests in flight; an arm on one pinned slot, one slot
    of BENCH_CTX.
    """
    arm, rep = str(res.get("arm")), res.get("repeat")
    facts = res.get("server_log_facts") or {}
    out = []
    if FLAVOR != "master":
        return out
    given = arm_spec_check(arm)
    if given and not facts.get("spec_started"):
        out.append(f"arm-run {arm} rep{rep}: its server log does not show {given!r} "
                   f"starting (added {facts.get('spec_types_added')}, context "
                   f"initialised {facts.get('spec_context_initialized')}, error "
                   f"{facts.get('spec_init_error')!r})")
    if arm_spec_type(arm) is None and facts.get("spec_lines"):
        out.append(f"arm-run {arm} rep{rep}: it was given no speculative type and its "
                   f"server log shows speculation lines")
    n = arm_own_concurrency(arm)
    want = n if n else (1 if PIN_SLOTS and CONCURRENCY == 1 else None)
    if want is not None and CTX.isdigit() and (facts.get("n_slots"), facts.get("n_ctx_slot")) \
            != (want, int(CTX)):
        out.append(f"arm-run {arm} rep{rep}: its server log shows n_slots "
                   f"{facts.get('n_slots')} and n_ctx_slot {facts.get('n_ctx_slot')}, "
                   f"not {want} and {CTX}")
    # the load pilot sends two requests after the warm-up's N at once
    if n and not LOAD_PILOT and (res.get("max_client_requests_in_flight") or 0) < n:
        out.append(f"arm-run {arm} rep{rep}: at most {res.get('max_client_requests_in_flight')} "
                   f"client requests were in flight, not {n}")
    return out


SCHEDULE: list[list[str]] = []
TEARDOWN: dict = {}
LOAD_FACTS: dict = {}


def position_counts(schedule: list[list[str]]) -> dict[str, list[int]]:
    # every arm of every row: Phase S's rows hold different arms
    pos: dict[str, list[int]] = {a: [] for order in schedule for a in order}
    for order in schedule:
        for i, a in enumerate(order):
            pos[a].append(i + 1)
    return pos


def is_position_balanced(pos: dict[str, list[int]]) -> bool:
    """Every arm visits every position the same number of times.

    Not "exactly once": that is the special case `repeats == len(arms)`, and
    requiring it rejected designs that are balanced. Two arms over four repeats
    puts each arm in each position twice, which is balanced; the first version
    of this refused it and would have pushed the caller to an unbalanced
    `cyclic` run instead.
    """
    if not pos:
        return False
    n = len(pos)
    per = len(next(iter(pos.values()))) / n
    if per != int(per) or per < 1:
        return False
    want = sorted(list(range(1, n + 1)) * int(per))
    return all(sorted(v) == want for v in pos.values())


def carryover_counts(sched: list[list[str]]) -> dict:
    """How often each arm immediately follows each other arm, within a repeat.

    A cyclic rotation balances POSITION and leaves this alone: in run V3 every
    capped arm followed its own uncapped twin in 18 of 20 arm-runs, so the mode
    and the predecessor were aliased and no analysis of that run could separate
    them. Counting is the only way to say whether a schedule fixed that.
    """
    out: dict = {}
    for row in sched:
        for a, b in zip(row, row[1:]):
            out.setdefault(b, {}).setdefault(a, 0)
            out[b][a] += 1
    return out


def is_carryover_balanced(sched: list[list[str]], arms: list[str]) -> bool:
    """Every ordered pair of distinct arms adjacent exactly once, within rows; for
    an odd number of arms, whose design is two squares, exactly twice."""
    c = carryover_counts(sched)
    want = {a for a in arms}
    times = 2 if len(arms) % 2 else 1
    for b in want:
        preds = c.get(b, {})
        if set(preds) != want - {b} or set(preds.values()) != {times}:
            return False
    return True


def williams_square(arms: list[str], seed: int) -> list[list[str]]:
    """A Latin square balanced for first-order carryover.

    First row `1, n, 2, n-1, 3, ...`, then each row is the previous one shifted
    by one. For even `n` the adjacent differences in that first row are all
    distinct, so every ordered pair of arms is adjacent exactly once across the
    square. Odd `n` needs two squares: the n rows and their reversals, 2n rows,
    every ordered pair adjacent exactly twice.

    The ROW order is then shuffled with `seed`. Rows run back to back, so the
    n-1 transitions between them are extra adjacencies that no n x n square can
    balance; shuffling makes them differ between sessions instead of repeating
    the same n-1 pairs every time.
    """
    n = len(arms)
    if n % 2:
        # An odd n is two squares: the n rows and each of them reversed. Every
        # ordered pair of arms is then adjacent exactly twice (Phase G's three
        # arms, six blocks). The row order is shuffled as for an even n.
        rows = [[arms[x] for x in r] for r in williams_base_rows(n)]
        rows += [list(reversed(r)) for r in rows]
        random.Random(seed).shuffle(rows)
        return rows
    first, lo, hi = [], 0, n - 1
    while lo <= hi:
        first.append(lo)
        lo += 1
        if lo <= hi:
            first.append(hi)
            hi -= 1
    rows = [[arms[(x + i) % n] for x in first] for i in range(n)]
    random.Random(seed).shuffle(rows)
    return rows


def build_schedule(arms: list[str], repeats: int, mode: str) -> list[list[str]]:
    """Build the arm order for every block, and refuse to call it balanced
    unless it is.

    `latin` is reserved for a schedule where every arm visits every position
    exactly once, which a cyclic rotation gives only when `repeats == len(arms)`.
    An earlier version generated the rotation for any pair and labelled the
    result `latin` regardless: three arms over four repeats produces rotations
    0, 1, 2, 0, so one arm sits in the same position twice while the manifest
    claimed balance. `cyclic` is that same rotation, named for what it is.
    """
    n = len(arms)
    if R_RUN and mode != "williams" and repeats != 1:
        # another order of several repeats would run unregistered rows under the manifest's registered sub-blocks
        sys.exit(f"BENCH_R_RUN=on: more than one repeat is Phase R's square, BENCH_ORDER=williams, not "
                 f"{mode} in {repeats}")
    if mode == "williams" and R_RUN:
        # Phase R's square: the registered sub-blocks (analysis/r_predictions.py `schedule`), the three of a
        # super-block joined into one row, so a repeat is a sub-block of each condition and its index theirs.
        # The exact arms are held here, not in r_problems: a retry's invocation runs one of them
        R_ = _r_predictions()
        if (arms, repeats, SCHEDULE_SEED) != (list(R_.ARMS), R_.SUB_BLOCKS, R_.SEED):
            sys.exit(f"BENCH_R_RUN=on: the square is Phase R's {len(R_.ARMS)} arms in the order "
                     f"{', '.join(R_.ARMS)}, in {R_.SUB_BLOCKS} sub-blocks with seed {R_.SEED}, not "
                     f"{', '.join(arms)} in {repeats} with seed {SCHEDULE_SEED}")
        return [[a for x in R_.schedule() if x["super"] == s for a in x["arms"]] for s in range(R_.SUPER_BLOCKS)]
    if S_RUN and mode != "williams" and repeats != 1:
        sys.exit(f"BENCH_S_RUN=on: more than one repeat is Phase S's square, BENCH_ORDER=williams, not "
                 f"{mode} in {repeats}")
    if mode == "williams" and S_RUN:
        # Phase S's square: the registered sub-blocks (analysis/s_predictions.py `schedule`), the three of a
        # super-block joined into one row, so a repeat is a super-block; an arm's record carries its
        # condition's sub-block (`s_sub_block`). The exact arms are held here: a retry's invocation runs one
        S_ = _s_square()
        if (arms, repeats, SCHEDULE_SEED) != (list(S_.ARMS), S_.SUPER_BLOCKS, S_.SEED):
            sys.exit(f"BENCH_S_RUN=on: the square is Phase {'V' if V_RUN else 'T' if T_RUN else 'S'}'s "
                     f"{len(S_.ARMS)} arms in the order "
                     f"{', '.join(S_.ARMS)}, in {S_.SUPER_BLOCKS} super-blocks with seed {S_.SEED}, not "
                     f"{', '.join(arms)} in {repeats} with seed {SCHEDULE_SEED}")
        return [[a for x in S_.schedule() if x["super"] == s for a in x["arms"]] for s in range(S_.SUPER_BLOCKS)]
    if mode == "williams" and Q_DESIGN:
        # Phase Q: the design's arms and rows; 8x6 runs the eight arms' square's first six rows, the square drawn
        # whole and checked balanced first, so the six rows are the registered square's
        want_n, want_rows = (int(x) for x in Q_DESIGN.split("x"))
        if (n, repeats) != (want_n, want_rows):
            sys.exit(f"BENCH_Q_DESIGN={Q_DESIGN} is {want_n} arms in {want_rows} blocks, not {n} in {repeats}")
        sched = williams_square(arms, SCHEDULE_SEED)
        if not is_carryover_balanced(sched, arms):
            sys.exit("BENCH_ORDER=williams produced a schedule that is not carryover-balanced; refusing to run "
                     "under a false label")
        return sched[:repeats]
    if mode == "williams":
        # one row per arm, two for an odd number of arms (two squares)
        rows_needed = 2 * n if n % 2 else n
        if repeats != rows_needed:
            sys.exit(f"BENCH_ORDER=williams is one row per arm: BENCH_REPEATS "
                     f"must be {rows_needed}, not {repeats}. The balance is a property of "
                     f"the whole square and a truncated one does not have it.")
        sched = williams_square(arms, SCHEDULE_SEED)
        if not is_carryover_balanced(sched, arms):
            sys.exit("BENCH_ORDER=williams produced a schedule that is not "
                     "carryover-balanced; refusing to run under a false label")
        return sched
    if mode == "mirrored":
        # Reversing an odd-length order leaves the middle element where it was, so
        # with an odd number of arms one of them holds the same position in every
        # block while the others alternate between the ends. Seen in the fifteen
        # arm-runs of a plan S attempt that was stopped for it, the middle arm at
        # position 2 in every block; over twelve blocks the schedule gives the
        # outer two {1: 6, 3: 6} and the middle one {2: 12}.
        #
        # Mean position is still balanced -- (1 + 3) / 2 is 2 -- so a LINEAR drift
        # within a block cancels for every arm. A first-position effect does not:
        # the outer arms take it half the time each and the middle one never, and
        # the arms are then not exchangeable. `is_position_balanced` says this
        # schedule is unbalanced and was only ever asked under `latin`, which is
        # the gap this closes.
        #
        # Not generalised to "refuse any mirrored schedule that is not
        # position-balanced": an EVEN arm count is also not balanced by that
        # definition, because the first arm never reaches the middle positions,
        # and that is the design run Y published. Mirroring balances mean position
        # and carryover direction, not occupancy. What is wrong here is the
        # asymmetry BETWEEN arms, which only an odd count produces.
        if n % 2 == 1:
            sys.exit(
                f"BENCH_ORDER=mirrored with {n} arms pins the middle one: "
                f"{arms[n // 2]!r} would hold position {n // 2 + 1} in every one "
                f"of the {repeats} blocks while the others alternate between the "
                f"ends. Mean position is still balanced, so a linear drift within "
                f"a block cancels, but a first-position effect does not, and the "
                f"arms are then not exchangeable. Use BENCH_ORDER=latin: for "
                f"{n} arms over a multiple of {n} repeats it puts every arm in "
                f"every position the same number of times.")
        sched = [arms if r % 2 == 0 else list(reversed(arms)) for r in range(repeats)]
    else:
        step = max(1, n // max(1, repeats))
        sched = [arms[(r * step) % n:] + arms[:(r * step) % n] for r in range(repeats)]
    if mode == "latin":
        pos = position_counts(sched)
        if not is_position_balanced(pos):
            sys.exit(
                f"BENCH_ORDER=latin asks for a position-balanced schedule and "
                f"{n} arms over {repeats} repeats does not give one: "
                + "; ".join(f"{a} at {v}" for a, v in list(pos.items())[:3])
                + f". Use a repeat count that is a multiple of {n} - "
                f"{n}, {2 * n}, {3 * n} - or BENCH_ORDER=cyclic to run the "
                f"rotation without claiming balance.")
    return sched


def run_arm(arm: str, rep: int) -> dict:
    extra = ARMS[arm_base(arm)]
    log_path = OUT / "server_logs" / f"{arm}__rep{rep}.log"
    # Caveat on this snapshot: the previous arm's server has been waited on, but
    # the driver can still report the outgoing process's utilisation and clocks
    # for a moment, so `gpu_before` occasionally shows ~0 MiB used alongside
    # 100 % utilisation. The continuous trace from bench/gpu_telemetry.sh is the
    # authority for GPU state; these two snapshots are a convenience.
    gpu_before = nvidia_smi()
    vram_before = vram_temp()
    mem_before = gpu_mem_used_mib()
    # load pilot: peak memory from before the server starts to before it stops
    mem_peak = PeakMemory().start() if LOAD_PILOT else None
    t_arm0 = time.perf_counter()
    n_flight = arm_concurrency(arm)
    proc = start_server(extra, log_path, args_of_arm=extra, cpus=arm_cpus(arm),
                        arm_env=arm_env_of(arm), server_bin=arm_server_bin(arm),
                        n_parallel=arm_own_concurrency(arm))
    try:
        try:
            ready_s = wait_health(PORT, proc=proc)
            props = server_props(PORT)
        except Exception as e:  # noqa: BLE001 - bad flags / OOM / model rejected
            # server_pid on every path: a kernel Xid line names the pid, and
            # that is how an Xid 109 is tied to its server
            return {"arm": arm, "repeat": rep, "ready_s": None, "server_pid": proc.pid,
                    "argv": proc._cmd,  # type: ignore[attr-defined]
                    "gpu_before": gpu_before, "gpu_after": nvidia_smi(),
                    "vram_temp_before": vram_before,
                    "vram_temp_after": vram_temp(),
                    "server_log": str(log_path.relative_to(OUT)),
                    "crashed": {"tag": "__startup__", "error": f"{type(e).__name__}: {e}",
                                "returncode": server_returncode(proc)},
                    "rows": []}
        crashed = None
        # full-shape warm-up: same length as the measured requests, so the
        # first measured prompt is not paying graph/alloc costs (v1 warmed up
        # with a single 8-token completion)
        try:
            # Warm up at the SAME batch width as the measurement: the first
            # batched decode otherwise pays graph and allocation costs that a
            # single warm-up request never triggers, and that cost would land
            # inside the measured window.
            _wu = ("You are concise.", "Warm up with a few sentences about the weather.")
            if n_flight == 1:
                chat(*_wu, hardcap=arm_is_hardcap(arm))
            else:
                wpool = _pool(n_flight)
                try:
                    for f in [wpool.submit(chat, *_wu, hardcap=arm_is_hardcap(arm))
                              for _ in range(n_flight)]:
                        f.result()
                except BaseException:
                    wpool.shutdown(wait=False, cancel_futures=True)
                    raise
                wpool.shutdown(wait=True)
        except Exception as e:  # noqa: BLE001
            return {"arm": arm, "repeat": rep, "ready_s": ready_s, "server_pid": proc.pid,
                    "argv": proc._cmd,  # type: ignore[attr-defined]
                    "gpu_before": gpu_before, "gpu_after": nvidia_smi(),
                    "vram_temp_before": vram_before,
                    "vram_temp_after": vram_temp(),
                    "server_log": str(log_path.relative_to(OUT)),
                    "crashed": {"tag": "__warmup__", "error": f"{type(e).__name__}: {e}",
                                "returncode": server_returncode(proc)},
                    "rows": []}
        off_before = _wall_offset()
        try:
            threads_before, threads_err = _thread_times(proc.pid), None
        except RuntimeError as e:
            threads_before, threads_err = {}, str(e)
        rows, crashed, wall_s = run_prompt_set(arm, rep, proc)
        try:
            threads_after = _thread_times(proc.pid)
        except RuntimeError as e:
            threads_after, threads_err = {}, threads_err or str(e)
        off_after = _wall_offset()
        n_tok = sum(r["predicted_n"] for r in rows)
        agg = n_tok / wall_s if wall_s > 0 else float("nan")
        peak = max_client_requests_in_flight(rows)
        if not LOAD_PILOT:
            print(f"    [{arm} rep{rep} {'AGGREGATE':13s}] {n_tok:>4d}tok in "
                  f"{wall_s:6.1f}s = {agg:6.1f} tok/s aggregate  "
                  f"(c={n_flight}, peak client requests in flight {peak})", flush=True)
        if peak < n_flight and not LOAD_PILOT:
            print(f"    [{arm} rep{rep}] WARNING: asked for {n_flight} client "
                  f"requests in flight, only ever observed {peak}. This arm-run "
                  f"does NOT measure concurrency.", flush=True)
        return {
            "arm": arm, "repeat": rep, "ready_s": ready_s,
            # who actually answered, read back from the server's own startup log
            "server_pid": proc.pid,
            # What the kernel says the mask IS, not what the driver asked for.
            # A treatment recorded as requested rather than as applied is a
            # treatment nobody checked; `taskset` could be missing, the mask
            # could be narrowed by a cgroup, and the run would look pinned.
            "cpus_requested": arm_cpus(arm) or None,
            "cpus_allowed": _cpus_allowed(proc.pid),
            "threads": int(THREADS) if THREADS else None,
            # The same threadpool's other two parameters. A null means the
            # flag was absent and the library default applied, 50 for poll
            # and 0 for cpu_strict on the build these runs use; an absent
            # FIELD meant nobody had considered it, which is what the first
            # seventy eight runs in this repository look like.
            # Read out of the argv this server was started with, not out of
            # BENCH_POLL. Plan S's third arm carries `--poll 0` in its OWN
            # flags, because BENCH_POLL is per invocation and cannot express
            # it, and the first version recorded the invocation's value: null
            # for that arm, which by the definition above says the default of
            # 50 applied to a server that ran at 0.
            "poll": _argv_int(proc._cmd, "--poll"),  # type: ignore[attr-defined]
            "poll_batch": _argv_int(proc._cmd, "--poll-batch"),  # type: ignore[attr-defined]
            "cpu_strict": _argv_int(proc._cmd, "--cpu-strict"),  # type: ignore[attr-defined]
            # What the OpenMP runtime was told, read back from the kernel. The
            # build these runs use is an OpenMP one, so this, and not `poll`,
            # is how its idle workers wait: `{}` is libgomp's default, which
            # spins before it sleeps.
            "server_env": _runtime_env(proc.pid),
            # And whether they did: each thread's processor time across the
            # measured requests, which is what spinning costs and sleeping does
            # not. Taken before the first measured request and after the last.
            "server_threads": ({"error": threads_err} if threads_err else
                               {"clk_tck": os.sysconf("SC_CLK_TCK"),
                                "threads": _thread_cpu(threads_before,
                                                       threads_after, proc.pid)}),
            "server_identity": dict(server_identity(log_path), props=props),
            # Taken per arm-run, not once per run: the run-level hash cannot
            # see a binary replaced between two arms.
            "server_lib_sha256": _server_lib_hashes(arm_server_bin(arm)),
            # And what it ACTUALLY mapped, which is a different question.
            # The line above hashes the directory beside the binary; this
            # one reads /proc/<pid>/maps, so it sees the CUDA runtime that
            # came from somewhere else entirely and that no manifest in
            # this repository has ever recorded.
            "server_mapped": _mapped_objects(proc.pid),
            "server_loaded_commit": server_identity(log_path).get("commit"),
            # `server_log_sha256` is filled in by the driver after the server is
            # stopped: hashing it here would hash a file still being written.
            # system-level metric, valid at every concurrency level
            "concurrency": n_flight,
            "ctx": arm_ctx(arm),
            "wall_s": wall_s,
            "aggregate_tok_s": agg,
            # Phase D's measure at every level: generated tokens over the time
            # from the first request sent to the last response, from the rows'
            # own windows rather than from the loop around them.
            "aggregate": aggregate_rate(rows),
            "max_client_requests_in_flight": peak,
            "max_in_flight": peak,  # deprecated alias, runs A-R used this name
            "argv": proc._cmd,  # type: ignore[attr-defined]
            "gpu_before": gpu_before, "gpu_after": nvidia_smi(),
            "vram_temp_before": vram_before,
            "vram_temp_after": vram_temp(),
            # What a sampler trace needs to be joined to this arm-run. Rows
            # carry `t_start` and `t_end` from `time.perf_counter()`, whose
            # origin is arbitrary; add an offset to get a Unix timestamp.
            "wall_clock": _wall_window(rows, off_before, off_after),
            "server_log": str(log_path.relative_to(OUT)),
            "crashed": crashed,
            "rows": rows,
        }
    finally:
        # Blocked, not ignored: a TERM or an INT that arrives now is delivered
        # once the server is down, instead of unwinding out of `stop_server`
        # before it has killed anything.
        _held = signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGINT, signal.SIGTERM})
        try:
            if mem_peak is not None:
                LOAD_FACTS[(arm, rep)] = {**mem_peak.stop(),
                                          "arm_run_s": time.perf_counter() - t_arm0}
            TEARDOWN[(arm, rep)] = stop_server(proc, baseline_mib=mem_before)
        finally:
            signal.pthread_sigmask(signal.SIG_SETMASK, _held)


# ------------------------------------------------------------------ Phase G ----
# bench/G_HARNESS.md, items 4 to 8 and 11: the server log's facts per request
# and per server, the kernel log of a crash and its class, the resumed arm-run,
# and the load pilot's record.

# `new prompt, ... task.n_tokens = N` opens a request's lines in the log
G_NEW_PROMPT = re.compile(r"\| task (\d+) \| new prompt, .*?task\.n_tokens = (\d+)")
G_CACHED = re.compile(r"\| task (\d+) \| cached n_tokens = (\d+), memory_seq_rm")
G_CHECKPOINT = re.compile(r"\| task (\d+) \| created context checkpoint .*?\bn_tokens = (\d+)")
G_DEGRADE = "Drafts may degrade"
G_N_UBATCH = re.compile(r"llama_context: n_ubatch\s+=\s+(\d+)")
G_N_CTX_SEQ = re.compile(r"llama_context: n_ctx_seq\s+=\s+(\d+)")
G_KV_LINE = re.compile(r"llama_kv_cache: size = .*?, K \(([A-Za-z0-9_]+)\):")
# an allocation failure while loading or serving: a failed memory margin, not a crash
G_ALLOC_FAIL = re.compile(r"out of memory|failed to allocate", re.I)
# an Xid line, with the pid it names when it names one
G_XID = re.compile(r"NVRM: Xid \(PCI:[^)]*\): (\d+)(?:, pid=([0-9]+))?")
G_ISO = re.compile(r"^(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:[.,]\d+)?)([+-]\d\d:?\d\d|Z)?")
# the timing lines a Phase G load pilot's log loses beyond TIMING_LINE's: the
# prompt's progress lines and the `n_gen = ..., tg = ...` line
G_TIMING_LINE = re.compile(r"prompt processing|n_gen\s*=|\btg\s*=|t/s\b")
# what a Phase G load-pilot row keeps: LOAD_PILOT_ROW's counts and these; of the
# times, prompt_ms alone (the cost and the limits are updated from it)
G_PILOT_ROW = LOAD_PILOT_ROW + ("doc", "level", "prompt_n", "usage_prompt_tokens", "expected_tokens", "prompt_ms",
                                "batch_starts", "expected_batch_starts", "batch_starts_ok", "prompt_n_ok",
                                "checkpoints", "degrade_lines", "limit_s", "within_limit", "attempt",
                                "server_instance", "server_pid", "offsets_zeroed")
# an instance's record in a load pilot: nothing timed
G_PILOT_SERVER = ("instance", "server_pid", "argv", "server_log", "server_identity", "server_lib_sha256",
                  "server_mapped", "server_loaded_commit", "server_env", "cpus_allowed", "warmup",
                  "server_log_facts", "ctx_facts", "server_log_sha256", "server_log_lines_scrubbed",
                  # Phase N's pilot alone has these (bench/N_HARNESS.md, item 4): the registration
                  # keeps each server's time from its start to ready
                  "n_pilot", "n_ready_s",
                  # Phase P's (bench/P_HARNESS.md, item 2): counts, no time
                  "slot_counts", "slot_problems", "kv_unified", "degrade_lines",
                  # Phase Q's (bench/Q_HARNESS.md, item 2): the sampling /props gives as the server's defaults
                  "props_sampling", "log_sampling_warmup")
G_PILOT_CRASH_DROP = ("t_request_s", "since_ready_s")
# the load pilot's memory sampler takes a reading every this many seconds
PEAK_INTERVAL_S = 0.5


def g_request_segments(text: str) -> list[dict]:
    """Each request's part of a server log, in order: from its `new prompt` line
    to the line before the next one. Per part: its task, task.n_tokens, the
    batch starts and checkpoints its task logged, and its `Drafts may degrade`
    lines."""
    lines = text.splitlines()
    opens = [(i, m) for i, x in enumerate(lines) for m in [G_NEW_PROMPT.search(x)] if m]
    out = []
    for j, (i, m) in enumerate(opens):
        end = opens[j + 1][0] if j + 1 < len(opens) else len(lines)
        seg = lines[i:end]
        task = m.group(1)
        out.append({
            "task": int(task), "n_tokens": int(m.group(2)),
            "batch_starts": [int(c.group(2)) for x in seg for c in [G_CACHED.search(x)] if c and c.group(1) == task],
            "checkpoints": [int(c.group(2)) for x in seg for c in [G_CHECKPOINT.search(x)]
                            if c and c.group(1) == task],
            "degrade_lines": sum(G_DEGRADE in x for x in seg),
        })
    return out


def g_ctx_facts(text: str, ctx: str) -> dict:
    """Per server: n_ubatch and n_ctx_seq of each context it built (the target
    first, the draft context second in an MTP arm), the K type of each K/V
    cache it allocated (the target's, its indexer's, then the draft's), and
    whether an allocation failed."""
    sm = G_MANIFEST.get("server_model") or {}
    ub = [int(x) for x in G_N_UBATCH.findall(text)]
    seq = [int(x) for x in G_N_CTX_SEQ.findall(text)]
    kv = G_KV_LINE.findall(text)
    return {"n_ubatch": ub, "n_ctx_seq": seq, "kv_k_types": kv,
            "n_ubatch_ok": bool(ub) and all(x == int(sm.get("n_ubatch", -1)) for x in ub),
            "n_ctx_seq_ok": bool(seq) and CTX.isdigit() and all(x == int(CTX) for x in seq),
            "target_k_f16": len(kv) >= 2 and kv[0] == "f16" and kv[1] == "f16",
            "alloc_failure": bool(G_ALLOC_FAIL.search(text))}


def g_row_facts(row: dict, seg: dict | None) -> dict:
    """A request's counts against what the manifest expects of it: prompt_n and
    usage.prompt_tokens (a reused prefix shows as fewer), the batch starts the
    log shows against the computed ones, the checkpoints and any `Drafts may
    degrade` line inside the request."""
    meta = G_META.get(row.get("tag"), {})
    n = meta.get("expected_tokens")
    sm = G_MANIFEST.get("server_model") or {}
    exp = g_expected_batch_starts(n, meta["user_start"], sm) if n and sm else None
    pn = (row.get("timings") or {}).get("prompt_n", row.get("prompt_n"))
    up = (row.get("usage") or {}).get("prompt_tokens", row.get("usage_prompt_tokens"))
    starts = seg["batch_starts"] if seg else None
    return {"prompt_n": pn, "usage_prompt_tokens": up, "expected_tokens": n,
            "prompt_ms": (row.get("timings") or {}).get("prompt_ms", row.get("prompt_ms")),
            # Phase H has no manifest of token counts: neither check exists, and None says so
            "prompt_n_ok": None if PROMPT_SET_NAME == "h100" else pn == n and up == n,
            "batch_starts": starts, "expected_batch_starts": exp,
            "batch_starts_ok": None if PROMPT_SET_NAME == "h100" else starts is not None and starts == exp,
            "checkpoints": seg["checkpoints"] if seg else None,
            "degrade_lines": seg["degrade_lines"] if seg else None,
            "log_n_tokens": seg["n_tokens"] if seg else None}


def _line_time(line: str) -> float | None:
    m = G_ISO.match(line.strip())
    if not m:
        return None
    tz = m.group(2) or ""
    if re.fullmatch(r"[+-]\d{4}", tz):
        tz = tz[:3] + ":" + tz[3:]
    try:
        import datetime as _dt
        return _dt.datetime.fromisoformat(m.group(1).replace(",", ".") + tz).timestamp()
    except ValueError:
        return None


def read_kernel_log(since: float) -> tuple[str | None, str | None]:
    """(text, None), or (None, why) when the kernel log could not be read."""
    argv = [x.replace("{since}", str(int(since))) for x in shlex.split(KERNEL_LOG_CMD)]
    try:
        p = subprocess.run(argv, capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired) as e:
        return None, f"{type(e).__name__}: {e}"
    if p.returncode != 0:
        return None, f"exit {p.returncode}: {p.stderr.strip()[:200]}"
    return p.stdout, None


def wait_xid_lines(pid: int, t0: float) -> tuple[str | None, str | None, list[str] | None]:
    """The kernel log since a server's start, read again every second for up to
    XID_WAIT_S while it holds no Xid line naming that server: (text, error,
    the server's Xid lines), the last two None and the error when it cannot be read."""
    t_end = time.monotonic() + XID_WAIT_S
    while True:
        klog, kerr = read_kernel_log(t0 - 1)
        xl = xid_lines_for(klog, pid, t0, time.time()) if klog is not None else None
        named = [x for x in xl or [] if (m := G_XID.search(x)) and m.group(2) is not None]
        if named or time.monotonic() >= t_end:
            return klog, kerr, xl
        time.sleep(1.0)


def xid_lines_for(text: str, pid: int, t0: float, t1: float) -> list[str]:
    """The kernel's Xid lines while a server ran, between t0 and t1 (a line
    whose time cannot be read is kept): those naming its pid and those naming
    no pid."""
    out = []
    for ln in text.splitlines():
        m = G_XID.search(ln)
        if not m:
            continue
        t = _line_time(ln)
        if t is not None and not (t0 - 1 <= t <= t1 + 1):
            continue
        if m.group(2) is None or int(m.group(2)) == pid:
            out.append(ln.strip())
    return out


def crash_class(xid_codes: list[int] | None, n4_line: bool) -> str:
    """P: an Xid 109 and no other Xid, and no n - 4 checkpoint line; D: the same
    with the line; O: anything else, a kernel log that could not be read
    (None) included."""
    if xid_codes is not None and set(xid_codes) == {109}:
        return "D" if n4_line else "P"
    return "O"


def _g_record_path(arm: str, rep: int) -> Path:
    return OUT / f"{arm}__rep{rep}.json"


def without_pending(res: dict) -> dict:
    """The arm-run as its record keeps it: no server entry holds the runner's count of a request
    still unanswered (`log_parts_unanswered`, Phase I), which a run stopped mid-request leaves."""
    if not any("log_parts_unanswered" in s for s in res.get("servers") or []):
        return res
    return {**res, "servers": [{k: v for k, v in s.items() if k != "log_parts_unanswered"}
                               for s in res.get("servers") or []]}


def _g_write(res: dict) -> None:
    rec = g_pilot_record(res) if LOAD_PILOT else without_pending(res)
    _g_record_path(res["arm"], res["repeat"]).write_text(record_json(rec) + "\n")


def _g_gate(arm: str, rep: int, k: int) -> dict:
    """BENCH_CRASH_GATE after a crash or a hang; anything but exit 0 fails it."""
    gf = OUT / f"crash_gate_{arm}__rep{rep}__s{k}.txt"
    try:
        gp = subprocess.run(CRASH_GATE, capture_output=True, text=True, timeout=120)
        rc, err, text = gp.returncode, None, gp.stdout + gp.stderr
    except Exception as e:  # noqa: BLE001 - a gate that cannot run has failed
        rc, err, text = -1, f"{type(e).__name__}: {e}", ""
    gf.write_text(text + (f"error {err}\n" if err else f"exit {rc}\n"))
    print(f"    [{arm} rep{rep} s{k} {'CRASH GATE':13s}] {' '.join(CRASH_GATE)}: "
          f"{err or 'exit ' + str(rc)}", flush=True)
    return {"argv": CRASH_GATE, "returncode": rc, "error": err, "output": gf.name}


def _t_headroom() -> dict:
    """The second host's card also drives a desktop, whose share moves (PREREGISTRATION.md, Phase T)."""
    return {"headroom_mib": _second_host().TEARDOWN_HEADROOM_MIB} if T_RUN or W_RUN else {}


def _g_stop(proc: subprocess.Popen, mem_before) -> dict:
    """stop_server with TERM and INT held, as run_arm's `finally` does."""
    held = signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGINT, signal.SIGTERM})
    try:
        return stop_server(proc, baseline_mib=mem_before, **_t_headroom())
    finally:
        signal.pthread_sigmask(signal.SIG_SETMASK, held)


def _is_timeout(e: BaseException) -> bool:
    return isinstance(e, TimeoutError) or (isinstance(e, urllib.error.URLError)
                                           and isinstance(getattr(e, "reason", None), TimeoutError))


def _g_stop_run(res: dict, marker: str, body: dict, code: int, results: list) -> None:
    """Write the arm-run so far, the marker, every arm-run so far, and exit."""
    _g_write(res)
    (OUT / marker).write_text(json.dumps(body, indent=2, ensure_ascii=False) + "\n")
    last = g_pilot_record(res) if LOAD_PILOT else without_pending(res)
    (OUT / "all_results.json").write_text(record_json(results + [last]) + "\n")
    print(f"\n=== RUN STOPPED: {marker} ===", flush=True)
    sys.exit(code)


def _g_finish_instance(arm: str, rep: int, inst: dict, rows: list[dict]) -> list[dict]:
    """Once an instance is stopped: its log's facts, and each of its answered
    rows' (item 7: the statistics per instance, with the warm-up's line first;
    item 8: the per-request counts). Returns the request segments."""
    lp = OUT / inst["server_log"]
    text = lp.read_text(errors="replace") if lp.is_file() else ""
    inst["server_log_facts"] = server_log_facts(text, arm_spec_check(arm))
    # the identity checks, per instance (validate_resume_run runs them again)
    if inst.get("server_identity") is not None:
        inst["identity_problems"] = check_identity(arm, rep, inst["server_identity"],
                                                   inst.get("server_lib_sha256") or {}, healthy=bool(rows),
                                                   instance=inst.get("instance"))
    inst["ctx_facts"] = g_ctx_facts(text, CTX)
    segs = g_request_segments(text)
    # Phase I: each row's part is the one its count before sending names, when the next
    # count (or the unanswered request's, or the log's end) shows one was written
    end = inst.pop("log_parts_unanswered", None)
    if STREAM and rows and all(isinstance(r.get("log_parts_before"), int) for r in rows):
        bounds = [r["log_parts_before"] for r in rows] + [len(segs) if end is None else end]
        for j, r in enumerate(rows):
            p = bounds[j]
            r.update(g_row_facts(r, segs[p] if bounds[j + 1] > p and p < len(segs) else None))
        body = None
    else:
        # the first `new prompt` is the warm-up's; the answered rows follow it in order
        body = segs[1:]
    for j, r in enumerate(rows if body is not None else []):
        r.update(g_row_facts(r, body[j] if j < len(body) else None))
    if Q_RUN:
        # Phase Q: each request's `-lv 4` sampling line, by the count of tasks launched before it was sent
        # (`log_parts_before`: the warm-up's line is the first); None where the log holds none for it
        sp = q_sampler_lines(text)
        inst["log_sampling_warmup"] = sp[0] if sp else None
        for r in rows:
            p = r.get("log_parts_before")
            r["log_sampling"] = sp[p] if isinstance(p, int) and 0 <= p < len(sp) else None
    counts = log_request_counts(text, len(rows), 1) if arm_spec_type(arm) else None
    for r, c in zip(rows, counts or []):
        r.update(c)
    inst["log_request_counts_paired"] = counts is not None if arm_spec_type(arm) else None
    if LOAD_PILOT and lp.is_file():
        inst["server_log_lines_scrubbed"] = g_scrub_pilot_log(lp)
    inst["server_log_sha256"] = sha256(str(lp)) if lp.is_file() else None
    return segs


def run_arm_resume(arm: str, rep: int, results: list) -> dict:
    """One arm-run under BENCH_RESUME=on: a loop over server instances.

    Instance k (from 1, per arm-run and invocation) logs to
    `server_logs/<arm>__rep<b>__s<k>.log`. A crash (a request that fails, a
    warm-up that fails, a server not ready within 300 s) is recorded, its server
    stopped, its kernel log read, the crash gate run (a failure writes
    CRASH_GATE_FAILED and exits 3), and the same request is sent again on
    instance k+1. A request gets two attempts in an invocation, then is left
    for the retry rounds; the arm-run ends at its fifth crash, its unanswered
    requests left for retry. Under BENCH_LOAD_PILOT=on a request gets four
    attempts, no arm-run ends at a crash count and nothing is left for retry;
    four crashed attempts of a request, a load failure among them, stop the
    pilot (LOAD_STOPPED.json, exit 5). A request unanswered within its limit
    while its server is alive is a hang (HANG.json, exit 4).
    """
    global K_SETTLE_PENDING
    extra = ARMS[arm_base(arm)]
    hardcap = arm_is_hardcap(arm)
    # Phase I: this arm's requests streamed (its warm-up's too), read by `chat_stream`
    streamed = arm_is_streamed(arm)
    attempts_max = 4 if LOAD_PILOT else 2
    crash_cap = None if LOAD_PILOT else 5
    gate_clocks = zeroed_gate_clocks(CRASH_GATE)
    res: dict = {"arm": arm, "repeat": rep, "block": BLOCK, "resume": True,
                 "crash_gate": CRASH_GATE, "offsets_zeroed": gate_clocks,
                 "concurrency": 1, "ctx": arm_ctx(arm), "argv": None,
                 "cpus_requested": arm_cpus(arm) or None, "threads": int(THREADS) if THREADS else None,
                 "gpu_before": nvidia_smi(), "vram_temp_before": vram_temp(),
                 "servers": [], "crashed": [], "rows": [], "left_for_retry": [], "unanswered": []}
    # Phase K: the arm-run's window, its limit's readings and its settling, kept beside the record
    kr = ({"arm": arm, "repeat": rep, "block": BLOCK, "limit": K_LIMIT, "dir": OUT.name, "limit_reads": [],
           "marks": {}, "requests": [], "starts": [], "stops": [], "settling": None, "settlings": [],
           "settling_crashes": [], "window_instance": None}
          if K_LIMIT is not None else None)
    # Phase K: this arm-run settles the card first (the invocation's first, after a change)
    settling = kr is not None and K_SETTLE_PENDING
    mem_peak = PeakMemory().start() if LOAD_PILOT else None
    t_arm0 = time.perf_counter()
    crashes_of: dict[str, list[dict]] = {}
    k = 0
    proc = inst = None
    parts = None
    inst_rows: list[dict] = []
    mem_before = None
    i = 0
    ended = False

    try:
        while i < len(PROMPTS):
            tag, sysmsg, usermsg = PROMPTS[i]
            meta = G_META.get(tag, {})
            limit = meta.get("limit_s", REQUEST_TIMEOUT_DEFAULT)
            timeout = REQUEST_TIMEOUT_DEFAULT if LOAD_PILOT else limit
            attempt = len(crashes_of.get(tag, [])) + 1
            phase, err, t_req0, sent = None, None, None, False
            if proc is None:
                k += 1
                log_path = OUT / "server_logs" / f"{arm}__rep{rep}__s{k}.log"
                mem_before = gpu_mem_used_mib()
                inst = {"instance": k, "server_log": str(log_path.relative_to(OUT)), "t_start_unix": time.time()}
                res["servers"].append(inst)
                check_driver()
                if kr is not None:
                    kr["limit_reads"].append(k_limit_read(f"{OUT.name} {arm} rep{rep} s{k} before its start"))
                    k_limit_stop(kr, res, results)
                    kr["starts"].append({"instance": k, "t": time.monotonic()})
                proc = start_server(extra, log_path, args_of_arm=extra, cpus=arm_cpus(arm),
                                    n_parallel=None, arm_env=arm_env_of(arm), server_bin=arm_server_bin(arm),
                                    draft_sampling=arm_draft_sampling(arm),
                                    model=arm_target(arm))
                parts = LogParts(log_path) if STREAM else None
                inst.update(server_pid=proc.pid, argv=proc._cmd)  # type: ignore[attr-defined]
                res["argv"] = res["argv"] or proc._cmd             # type: ignore[attr-defined]
                try:
                    inst["ready_s"] = wait_health(PORT, proc=proc)
                    if N_BUILD and LOAD_PILOT:
                        inst["n_ready_s"] = inst["ready_s"]
                    inst["ready_perf"] = time.perf_counter()
                    inst["wall_offset"] = _wall_offset()
                    props = server_props(PORT)
                    if Q_RUN:
                        inst["props_sampling"] = q_props_sampling(PORT)
                except Exception as e:  # noqa: BLE001 - not ready, or exited before
                    phase, err = "startup", e
                if phase is None:
                    inst.update(server_identity=dict(server_identity(log_path), props=props),
                                server_lib_sha256=_server_lib_hashes(arm_server_bin(arm)),
                                server_mapped=_mapped_objects(proc.pid),
                                server_loaded_commit=server_identity(log_path).get("commit"),
                                server_env=_runtime_env(proc.pid), cpus_allowed=_cpus_allowed(proc.pid))
                    t_wu0 = time.perf_counter()
                    try:
                        chat("You are concise.", "Warm up with a few sentences about the weather.",
                             sampling=q_sampling(arm) if Q_RUN else None,
                             hardcap=hardcap, timeout=REQUEST_TIMEOUT_DEFAULT, stream=streamed)
                        inst["warmup"] = {"ok": True}
                        if N_BUILD and LOAD_PILOT:
                            inst["n_pilot"] = n_pilot_facts(proc.pid)
                    except Exception as e:  # noqa: BLE001
                        inst["warmup"] = {"ok": False, "error": f"{type(e).__name__}: {e}"}
                        # a warm-up unanswered while its server lives is a hang too
                        if _is_timeout(e) and not server_exited(proc):
                            # g_hang stops it: the `finally` below has no server left to stop
                            hung, proc = proc, None
                            g_hang(res, results, arm, rep, "__warmup__", attempt, k, hung, inst, inst_rows,
                                   REQUEST_TIMEOUT_DEFAULT, REQUEST_TIMEOUT_DEFAULT, t_wu0, mem_before)
                        phase, err = "warmup", e
            if phase is None and kr is not None and "start" not in kr["marks"]:
                # Phase K: after a change of the limit the invocation's first arm-run settles the card
                # on its warmed-up server; then the window's first mark, before the first request
                if settling:
                    srec, serr = k_settle(arm, rep, k, hardcap, streamed)
                    kr["settlings"].append(srec)
                    if serr is not None:
                        if _is_timeout(serr) and not server_exited(proc):
                            # a hang stops the run, as one in an arm-run does
                            proc, hung = None, proc
                            k_write(kr)
                            g_hang(res, results, arm, rep, "__settling__", attempt, k, hung, inst, inst_rows,
                                   limit, timeout, time.perf_counter(), mem_before)
                        # a crash: the settling starts again on a new server, warmed up
                        k_settle_crash(arm, rep, k, proc, inst, mem_before, "request", serr, kr, res, results)
                        proc = inst = None
                        continue
                    settling = K_SETTLE_PENDING = False
                    kr["settling"] = srec
                kr["window_instance"] = k
                kr["marks"]["start"] = k_mark(arm, rep, "start")
            if phase is None and N_BUILD:
                # Phase N: no measured request reaches a server that has not completed its warm-up
                why = n_warmup_problem(inst)
                if why:
                    stopped, proc = proc, None
                    inst["teardown"] = _g_stop(stopped, mem_before)
                    _g_finish_instance(arm, rep, inst, inst_rows)
                    _g_stop_run(res, "NO_WARMUP.json", {"arm": arm, "repeat": rep, "block": BLOCK, "tag": tag,
                                                        "attempt": attempt, "instance": k, "why": why}, 6, results)
            if phase is None:
                # Phase I: the log's parts before this request, so that its own part is known
                pb = parts.count() if STREAM and parts is not None else None
                if pb is not None:
                    inst["log_parts_unanswered"] = pb
                t_req0 = time.perf_counter()
                since_ready = t_req0 - inst["ready_perf"]
                sent = True
                k_send = time.monotonic()
                try:
                    r = chat(sysmsg, usermsg, hardcap=hardcap, timeout=timeout, stream=streamed,
                             sampling=q_sampling(arm) if Q_RUN else None)
                except StreamBroken as e:
                    # Phase I: not answered. A server that died makes it a crash; on a live one the
                    # attempt is a row that does not count, sent again in the retry rounds. A connection
                    # refused or closed before any status line, after a broken stream on this server, is
                    # the server going down with that stream: a crash, whether or not it has exited yet
                    # (it is stopped below). A request with no status line by its deadline is a hang,
                    # as every request is (TimeoutError, below), not this
                    if (not e.reached and prev_stream_broken(inst_rows)) or stream_server_gone(proc):
                        phase, err = "request", e
                    else:
                        r = e.partial
                except Exception as e:  # noqa: BLE001
                    if _is_timeout(e) and not server_exited(proc):
                        hung, proc = proc, None
                        g_hang(res, results, arm, rep, tag, attempt, k, hung, inst, inst_rows, limit, timeout,
                               t_req0, mem_before)
                    phase, err = "request", e
                if kr is not None:
                    kr["requests"].append({"tag": tag, "attempt": attempt, "instance": k, "t_send": k_send,
                                           "t_recv": time.monotonic(), "answered": phase is None})
                if phase is None:
                    r.update(tag=tag, doc=meta.get("doc"), level=meta.get("level"), limit_s=limit,
                             within_limit=r["wall_ms"] / 1000.0 <= limit, attempt=attempt,
                             server_instance=k, server_pid=proc.pid, since_ready_s=since_ready,
                             offsets_zeroed=gate_clocks, crash_gate=CRASH_GATE, block=BLOCK)
                    if STREAM:
                        r["streamed"] = streamed
                        r["log_parts_before"] = pb
                        inst.pop("log_parts_unanswered", None)
                    if Q_RUN:
                        # Phase Q: the request's own sampling, its server's draft sampling, and KN1's rule
                        out_kn1, why_kn1 = q_kn1(attempt, k, q_after_broken(res["rows"]))
                        r.update(zip(Q_ROW[:5], (q_sampling(arm), parse_arm(arm).get("draft_sampling"), Q_ROUND,
                                                 out_kn1, why_kn1)))
                    res["rows"].append(r)
                    inst_rows.append(r)
                    if LOAD_PILOT:
                        print(f"    [{arm} rep{rep} s{k} {tag:18s}] {r['predicted_n']:>4d}tok "
                              f"{r.get('finish_reason')} attempt {attempt}", flush=True)
                    else:
                        _report(arm, rep, r)
                    i += 1
                    continue
            if settling and phase in ("startup", "warmup"):
                # Phase K: before one complete settling a crash is the settling's, not the arm-run's
                k_settle_crash(arm, rep, k, proc, inst, mem_before, phase, err, kr, res, results)
                proc = inst = None
                continue
            # a crash: the server stopped, its log and kernel log read, the gate run
            t_crash = time.perf_counter()
            pid = proc.pid
            rc = server_returncode(proc)
            if kr is not None:
                kr["stops"].append({"instance": k, "t": time.monotonic(), "why": phase})
            inst["teardown"] = _g_stop(proc, mem_before)
            proc = None
            if kr is not None:
                kr["limit_reads"].append(k_limit_read(f"{OUT.name} {arm} rep{rep} s{k} after its stop"))
                k_limit_stop(kr, res, results)
            lp = OUT / inst["server_log"]
            text = lp.read_text(errors="replace") if lp.is_file() else ""
            klog, kerr, xl = wait_xid_lines(pid, inst["t_start_unix"])
            codes = sorted({int(G_XID.search(x).group(1)) for x in xl}) if xl is not None else None
            # the warm-up's part, the answered rows' parts, then this request's
            segs = g_request_segments(text)
            idx = 1 + len(inst_rows)
            # Phase I: a server that outlived BENCH_STREAM_EXIT_WAIT_S after a broken stream, and then
            # refused or closed the next request's connection before any status line, died of the
            # broken one when the log shows the broken request's own part and none for this one
            # (each request's part known by the count before it was sent, never by position): the
            # crash is that request's sending (its row does not count, and analysis/i_report.py
            # weighs its prompt once), and this request is sent again, its attempt unspent. Any
            # other case keeps this request's own crash: it got a status line, it has its own part
            # of the log, or the broken request has none.
            prev = inst_rows[-1] if inst_rows else None
            pb = inst.get("log_parts_unanswered") if STREAM else None
            moved = (STREAM and phase == "request" and isinstance(err, StreamBroken) and not err.reached
                     and prev_stream_broken(inst_rows) and isinstance(pb, int)
                     and isinstance(prev.get("log_parts_before"), int) and prev["log_parts_before"] < pb
                     and len(segs) == pb)
            ctag, cattempt = (prev["tag"], prev["attempt"]) if moved else (tag, attempt)
            # the record describes the sending it is charged to: the broken request's. Its t_request_s
            # runs to that stream's break; an own crash's runs from the request to the server's stop
            cmeta = G_META.get(ctag, {}) if moved else meta
            if moved:
                idx = prev["log_parts_before"]
                cerror = f"StreamBroken: {(prev.get('stream') or {}).get('error')}"
                c_t_request = prev["wall_ms"] / 1000.0
                c_since_ready = prev.get("since_ready_s")
            else:
                if isinstance(pb, int):
                    idx = pb
                cerror = f"{type(err).__name__}: {err}"
                c_t_request = (t_crash - t_req0) if t_req0 is not None else None
                c_since_ready = (t_req0 - inst["ready_perf"]) if t_req0 is not None else None
            seg = segs[idx] if phase == "request" and len(segs) > idx else None
            n_log = seg["n_tokens"] if seg else cmeta.get("expected_tokens")
            n4 = bool(seg and n_log is not None and (n_log - 4) in seg["checkpoints"])
            alloc = bool(G_ALLOC_FAIL.search(text))
            cls = crash_class(codes, n4)
            entry = {"arm": arm, "repeat": rep, "block": BLOCK, "tag": ctag, "doc": cmeta.get("doc"),
                     "level": cmeta.get("level"), "attempt": cattempt, "server_instance": k, "server_pid": pid,
                     "phase": phase, "error": cerror, "returncode": rc,
                     "class": cls, "xid_lines": xl, "xid_codes": codes, "kernel_log_read": klog is not None,
                     "kernel_log_error": kerr,
                     "last_batch_start": (seg["batch_starts"][-1] if seg and seg["batch_starts"] else None),
                     "n4_checkpoint": n4,
                     "location": ("after n - 4" if n4 else "prefill") if phase == "request" else "before the request",
                     "alloc_failure": alloc,
                     "load_failure": phase == "startup" and not alloc and not (codes and 109 in codes),
                     # Phase H: a sent prompt's tokens are not known here (analysis/h_report.py counts them)
                     "sent": sent, "prompt_tokens_sent": ((None if PROMPT_SET_NAME == "h100"
                                                           else cmeta.get("expected_tokens", 0)) if sent else 0),
                     # Phase H: no prompt's tokens are known before it is sent; the log's count, when it got that far
                     **({"log_n_tokens": n_log} if PROMPT_SET_NAME == "h100" else {}),
                     "t_request_s": c_t_request,
                     "since_ready_s": c_since_ready,
                     **({"found_by": tag, "found_by_error": f"{type(err).__name__}: {err}"} if moved else {})}
            res["crashed"].append(entry)
            crashes_of.setdefault(ctag, []).append(entry)
            print(f"    [{arm} rep{rep} s{k} {ctag:18s}] CRASH ({phase}, class {cls}, attempt {cattempt}): "
                  f"{type(err).__name__}{f', found by {tag}' if moved else ''}", flush=True)
            inst["wall_offset_end"] = _wall_offset()
            _g_finish_instance(arm, rep, inst, inst_rows)
            inst, inst_rows = None, []
            # the record first, so a gate that hangs or fails leaves the crash on disk
            _g_write(res)
            if CRASH_GATE:
                gate = _g_gate(arm, rep, k)
                entry["crash_gate"] = gate
                if gate.get("returncode") != 0:
                    (OUT / "CRASH_GATE_FAILED").write_text(f"{arm} rep{rep} s{k}\n")
                    _g_stop_run(res, "RUN_FAILED.json",
                                {"problems": [f"after {arm} rep{rep} instance {k} crashed, {' '.join(CRASH_GATE)} "
                                              f"failed ({gate.get('error') or 'exit ' + str(gate['returncode'])}), "
                                              f"so the run stopped"],
                                 "stopped_by_crash_gate": True, "observed_arm_runs": len(results) + 1,
                                 "completed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}, 3, results)
            mine = crashes_of.get(tag, [])
            if len(mine) >= attempts_max:
                if LOAD_PILOT:
                    if any(c["load_failure"] for c in mine):
                        _g_stop_run(res, "LOAD_STOPPED.json",
                                    {"arm": arm, "repeat": rep, "tag": tag,
                                     "attempts": [{"attempt": c["attempt"], "class": c["class"],
                                                   "phase": c["phase"], "error": c["error"],
                                                   "load_failure": c["load_failure"],
                                                   "kernel_log_read": c["kernel_log_read"]} for c in mine]},
                                    5, results)
                    res["unanswered"].append(tag)
                else:
                    res["left_for_retry"].append(tag)
                i += 1
            if crash_cap is not None and len(res["crashed"]) >= crash_cap:
                rest = [t for t, _, _ in PROMPTS[i:]]
                res["left_for_retry"] += rest
                print(f"    [{arm} rep{rep}] {len(res['crashed'])} crashes: {len(rest)} requests left for retry",
                      flush=True)
                break
        # Phase K: the window's second mark, after the last response, before the server is told to stop
        if kr is not None and "start" in kr["marks"]:
            kr["marks"]["end"] = k_mark(arm, rep, "end")
        ended = True
    finally:
        held = signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGINT, signal.SIGTERM})
        try:
            if proc is not None:
                if kr is not None:
                    kr["stops"].append({"instance": inst["instance"], "t": time.monotonic(), "why": "end"})
                inst["teardown"] = stop_server(proc, baseline_mib=mem_before)
                proc = None
                if kr is not None:
                    kr["limit_reads"].append(k_limit_read(f"{OUT.name} {arm} rep{rep} s{inst['instance']} "
                                                          f"after its stop"))
            # a pilot stopped mid-instance (DriverGone, TERM): its server is
            # stopped and its log loses the timing lines all the same
            if LOAD_PILOT and not ended and inst is not None and "server_log_sha256" not in inst:
                lp = OUT / inst["server_log"]
                if lp.is_file():
                    inst["server_log_lines_scrubbed"] = g_scrub_pilot_log(lp)
            if mem_peak is not None:
                res["load_pilot"] = {**mem_peak.stop(), "arm_run_s": time.perf_counter() - t_arm0,
                                     "peak_interval_s": PEAK_INTERVAL_S}
            if kr is not None:
                kr["completed"] = ended
                k_write(kr)
        finally:
            signal.pthread_sigmask(signal.SIG_SETMASK, held)
    if inst is not None:
        inst["wall_offset_end"] = _wall_offset()
        _g_finish_instance(arm, rep, inst, inst_rows)
    res["gpu_after"] = nvidia_smi()
    res["vram_temp_after"] = vram_temp()
    res["server_pids"] = [s.get("server_pid") for s in res["servers"]]
    if Q_RUN:
        # Phase Q: the client's requests in flight at once, from each row's send and answer times (one, as Phase P
        # requires of its one-in-flight arms)
        res["max_client_requests_in_flight"] = max_client_requests_in_flight(res["rows"])
    if kr is not None:
        k_limit_stop(kr, res, results)
    return res


# ------------------------------------------------------------------ Phase P ----
# bench/P_HARNESS.md, item 2: one server an arm-run, N workers drawing from one queue in the file's
# order, each with its own slot; a crash is one event for the server instance.

# a task's lines at -lv 4 (tools/server/server-context.cpp at 4897f076): the slot that took it, and its
# own draft counts, printed by `print_timing` when it ends
P_PROCESSING = re.compile(r"\bid\s+(\d+) \| task (\d+) \| processing task, is_child = 0")
P_DRAFT_ACC = re.compile(r"\bid\s+(\d+) \| task (\d+) \| draft acceptance = [0-9.]+ \(\s*(\d+) accepted /\s*(\d+) "
                         r"generated\)")
P_ACC_POS = re.compile(r"\bid\s+(\d+) \| task (\d+) \|\s+acc per pos = \(([^)]*)\)")
P_CUDA_ERROR = re.compile(r"CUDA error")
# `initializing, n_slots = N, n_ctx_slot = M, kv_unified = 'false'` (server-context.cpp)
P_KV_UNIFIED = re.compile(r"initializing, n_slots = \d+, n_ctx_slot = \d+, kv_unified = '([a-z]+)'")
# `slot      release: id  0 | task 144 | stop processing: n_tokens = 402, truncated = 0`: the task finished
P_RELEASE = re.compile(r"\bid\s+(\d+) \| task (\d+) \| stop processing")
P_LOCAL = threading.local()


def p_log_tasks(text: str, one: bool = False) -> list[dict]:
    """Every task a server processed, in the order it began: the slot that took it, `task.n_tokens`
    (its `new prompt` line), the batch starts and checkpoints it logged and its own draft counts. A line
    is a task's when it names the task's id. `Drafts may degrade` names no task. At one in flight
    (`one`) it is the one task running's, Phase N's rule per request: a task's `degrade_lines` counts
    the lines between its `processing task` line and its release, a warm-up's included (it drops no
    request), and a line while no task runs is none's. With requests in flight it cannot be placed: a
    task's `degrade_lines` is None, and the instance counts them (`p_finish_instance`)."""
    order: list[dict] = []
    by: dict[int, dict] = {}
    running: dict | None = None
    for ln in text.splitlines():
        m = P_PROCESSING.search(ln)
        if m:
            t = {"slot": int(m.group(1)), "task": int(m.group(2)), "n_tokens": None, "batch_starts": [],
                 "checkpoints": [], "degrade_lines": 0 if one else None, "draft_accepted": None,
                 "draft_generated": None, "acc_per_pos": None, "released": False}
            order.append(t)
            by[t["task"]] = t
            running = t
            continue
        if one and G_DEGRADE in ln:
            if running is not None and not running["released"]:
                running["degrade_lines"] += 1
            continue
        for rx, fill in ((G_NEW_PROMPT, lambda t, m: t.update(n_tokens=int(m.group(2)))),
                         (G_CACHED, lambda t, m: t["batch_starts"].append(int(m.group(2)))),
                         (G_CHECKPOINT, lambda t, m: t["checkpoints"].append(int(m.group(2))))):
            m = rx.search(ln)
            if m and int(m.group(1)) in by:
                fill(by[int(m.group(1))], m)
                break
        else:
            m = P_RELEASE.search(ln)
            if m and int(m.group(2)) in by:
                by[int(m.group(2))]["released"] = True
                continue
            m = P_DRAFT_ACC.search(ln)
            if m and int(m.group(2)) in by:
                by[int(m.group(2))].update(draft_accepted=int(m.group(3)), draft_generated=int(m.group(4)))
                continue
            m = P_ACC_POS.search(ln)
            if m and int(m.group(2)) in by:
                by[int(m.group(2))]["acc_per_pos"] = [float(x) for x in m.group(3).split(",") if x.strip()]
    return order


def p_match_tasks(tasks: list[dict], rows: list[dict], failed: list[dict]) -> tuple[dict, dict]:
    """Each answered row's task and each failed request's, by slot: a slot's first task is its
    warm-up's, then its requests' in the order its worker sent them (a worker sends its next request
    when its last has ended), a failed request last. ({row index: task}, {failed index: task})."""
    rt, ft = {}, {}
    for s in sorted({t["slot"] for t in tasks}):
        ts = [t for t in tasks if t["slot"] == s][1:]
        mine = sorted((i for i, r in enumerate(rows) if r.get("slot") == s), key=lambda i: rows[i]["t_start"])
        for j, i in enumerate(mine):
            if j < len(ts):
                rt[i] = ts[j]
        for j, i in enumerate(i for i, f in enumerate(failed) if f.get("slot") == s):
            if len(mine) + j < len(ts):
                ft[i] = ts[len(mine) + j]
    return rt, ft


def p_slot_problems(tasks: list[dict], rows: list[dict], failed: list[dict], n: int) -> list[str]:
    """The log's `processing task` lines per slot against the record: each of the N slots took the
    warm-up's request and then the requests the record holds for it, no other slot took any."""
    out = []
    logged = {}
    for t in tasks:
        logged[t["slot"]] = logged.get(t["slot"], 0) + 1
    want = {s: 1 for s in range(n)}
    for r in list(rows) + list(failed):
        s = r.get("slot")
        if not isinstance(s, int) or not 0 <= s < n:
            out.append(f"a request of {r.get('tag')} names slot {s!r}, not one of the {n} slots")
            continue
        want[s] += 1
    if logged != want:
        out.append(f"the log's tasks per slot {dict(sorted(logged.items()))} are not the record's "
                   f"{dict(sorted(want.items()))} (a warm-up a slot, then its requests)")
    return out


def p_crash_class(xid_codes: list[int] | None, cuda_error: bool, other_fault: bool, n4_lines: list[bool]) -> str:
    """analysis/p_predictions.py's `crash_class` for one server instance (tests hold the two equal): O for
    any Xid but a lone 109, a CUDA error line, Phase I's other O faults (`other_fault`: an HTTP error or a
    broken stream from a live server), no Xid at all or a kernel log that could not be read (None); else,
    with a lone Xid 109, D if tasks are in flight and every one has its n - 4 line, P otherwise, none in
    flight (at startup) included. A warm-up in flight counts by its own n - 4 line, the deviation from
    Phase I the section states."""
    xids = list(xid_codes) if xid_codes is not None else []
    if xid_codes is None or not xids or any(x != 109 for x in xids) or cuda_error or other_fault:
        return "O"
    return "D" if n4_lines and all(n4_lines) else "P"


def _p_worker_init(counter, lock) -> None:
    """A Phase P worker: TERM and INT blocked (`_quiet_thread`), and its slot, the next of 0 to N - 1, set
    once for the thread's life."""
    _quiet_thread()
    with lock:
        P_LOCAL.slot = next(counter)


def p_pool(n: int) -> cf.ThreadPoolExecutor:
    import itertools
    return cf.ThreadPoolExecutor(max_workers=n, initializer=_p_worker_init, initargs=(itertools.count(), threading.Lock()))


P_PILOT_LONG = [t for t in os.environ.get("BENCH_P_PILOT_LONG", "").split(",") if t.strip()]
if P_PILOT_LONG and not (P_RUN and LOAD_PILOT):
    sys.exit("BENCH_P_PILOT_LONG is Phase P's load pilot's list: it needs BENCH_P_RUN=on and BENCH_LOAD_PILOT=on")


def p_sends_long(arm: str) -> bool:
    """Whether an arm-run sends BENCH_P_PILOT_LONG's prompts: in a load pilot, an MTP arm at N in flight."""
    return bool(LOAD_PILOT and arm_spec_type(arm) and arm_concurrency(arm) > 1)


def p_prompts_for(arm: str) -> list[tuple[str, str, str]]:
    """An arm-run's requests in the order they are queued: the prompt file's (its first two in a load
    pilot), and in a load pilot each MTP arm at N in flight then sends BENCH_P_PILOT_LONG's prompts."""
    out = list(PROMPTS)
    if p_sends_long(arm):
        have = {t for t, _, _ in out}
        by = {t: x for x in H_ALL_PROMPTS for t in [x[0]]}
        out += [by[t] for t in P_PILOT_LONG if t in by and t not in have]
    return out


def p_collapse_facts(r: dict) -> dict:
    """The collapse detector of analysis/p_predictions.py on a response: its rule and repeat unit, counts and
    text a load pilot may keep."""
    P_ = _p_predictions()
    rule = P_.collapse(r)
    text = (r.get("reasoning_content") or "") + (r.get("content") or "")
    unit = P_.repeat_unit(P_.tail(text, r.get("predicted_n") or 0)) if rule == "repeat" else None
    return {"collapse": rule, "collapse_unit": unit}


_P_PRED = None


def _p_predictions():
    """analysis/p_predictions.py, imported once when first needed."""
    global _P_PRED
    if _P_PRED is None:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
        import p_predictions as _pp  # noqa: E402
        _P_PRED = _pp
    return _P_PRED


def r_collapse_facts(arm: str, r: dict) -> dict:
    """Phase R's detector (analysis/r_predictions.py `collapse`) on a response of `arm`, in Phase P's two
    fields: the repeat rule's units run to 64 characters, and the acceptance rule applies from depth 2 alone."""
    R_ = _r_predictions()
    got = R_.collapse(r, R_.depth_of(arm))
    rule = got[0] if got else None
    return {"collapse": rule, "collapse_unit": R_.repeat_unit(R_.tail_of(r)) if rule == "repeat" else None}


_R_PRED = None


def _r_predictions():
    """analysis/r_predictions.py, Phase R's arms, sub-blocks and detector, imported once when first needed."""
    global _R_PRED
    if _R_PRED is None:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
        import r_predictions as _rp  # noqa: E402
        _R_PRED = _rp
    return _R_PRED


_S_PRED = None


def _s_predictions():
    """analysis/s_predictions.py, Phase S's arms, sub-blocks and prompt file, imported once when first needed."""
    global _S_PRED
    if _S_PRED is None:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
        import s_predictions as _sp  # noqa: E402
        _S_PRED = _sp
    return _S_PRED


def _v_square():
    """Phase V's square under Phase S's names: its twenty arms (the control's among them), super-blocks, seed,
    sub-blocks and prompt file."""
    V_ = _v_predictions()
    return types.SimpleNamespace(ARMS=V_.ARMS + V_.AA_ARMS, SUPER_BLOCKS=V_.SUB_BLOCKS, SEED=V_.SEED,
                                 schedule=V_.schedule, PROMPTS=V_.PROMPTS, PROMPTS_SHA=V_.PROMPTS_SHA)


def _s_square():
    """The arms, super-blocks, seed and sub-blocks of the BENCH_S_RUN square: Phase V's, Phase T's, or Phase
    S's."""
    return _v_square() if V_RUN else _t_predictions() if T_RUN else _s_predictions()


def s_sub_block(arm: str, row: int) -> int:
    """The sub-block of its condition that `arm` runs in Phase S's super-block `row`: the index its record
    carries."""
    sched = (_v_square() if V_RUN else _s_predictions()).schedule()
    return next(x["sub"] for x in sched if x["super"] == row and arm in x["arms"])


_D_REPORT = None


def _d_report():
    """analysis/d_report.py, whose `full_load_window` is family F's measure, imported once when first needed."""
    global _D_REPORT
    if _D_REPORT is None:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
        import d_report as _dr  # noqa: E402
        _D_REPORT = _dr
    return _D_REPORT


def p_finish_instance(arm: str, rep: int, inst: dict, rows: list[dict], failed: list[dict] | None = None) -> list[dict]:
    """`_g_finish_instance` for Phase P: each row's log facts from its own task, found by its slot; the log's
    tasks per slot against the record; the step counts per request from the statistics line at one in
    flight, and from each task's own `draft acceptance` line at every level. Returns the tasks."""
    failed = failed or []
    lp = OUT / inst["server_log"]
    text = lp.read_text(errors="replace") if lp.is_file() else ""
    inst["server_log_facts"] = server_log_facts(text, arm_spec_check(arm))
    if inst.get("server_identity") is not None:
        inst["identity_problems"] = check_identity(arm, rep, inst.get("server_identity"),
                                                   inst.get("server_lib_sha256") or {}, healthy=bool(rows),
                                                   instance=inst.get("instance"))
    inst["ctx_facts"] = g_ctx_facts(text, CTX)
    inst.pop("log_parts_unanswered", None)
    n = arm_concurrency(arm)
    tasks = p_log_tasks(text, one=n == 1)
    rt, _ = p_match_tasks(tasks, rows, failed)
    for i, r in enumerate(rows):
        t = rt.get(i)
        r.update(g_row_facts(r, t))
        r["log_task"] = t["task"] if t else None
        r["log_draft_accepted"] = t["draft_accepted"] if t else None
        r["log_draft_generated"] = t["draft_generated"] if t else None
        r["log_acc_per_pos"] = t["acc_per_pos"] if t else None
    counts = log_request_counts(text, len(rows), 1) if arm_spec_type(arm) and n == 1 else None
    for r, c in zip(sorted(rows, key=lambda r: r["t_start"]), counts or []):
        r.update(c)
    inst["log_request_counts_paired"] = (counts is not None) if arm_spec_type(arm) and n == 1 else None
    inst["degrade_lines"] = sum(G_DEGRADE in ln for ln in text.splitlines())
    m = P_KV_UNIFIED.findall(text)
    inst["kv_unified"] = m[-1] if m else None
    inst["slot_counts"] = {str(s): sum(1 for t in tasks if t["slot"] == s) for s in sorted({t["slot"] for t in tasks})}
    inst["slot_problems"] = p_slot_problems(tasks, rows, failed, n)
    if LOAD_PILOT and lp.is_file():
        inst["server_log_lines_scrubbed"] = g_scrub_pilot_log(lp)
    inst["server_log_sha256"] = sha256(str(lp)) if lp.is_file() else None
    return tasks


def run_arm_p(arm: str, rep: int, results: list) -> dict:
    """One Phase P arm-run: one server, no resume. The server is warmed up with N streamed requests at once,
    one a slot; then N workers, each sending its slot as `id_slot`, draw the requests from one queue in the
    file's order, a worker sending its next request when its last has ended. A request that fails on a dead
    server is a crash: no further request is sent, the requests in flight end, and the crash is one event for
    the server instance (`p_crash_class`), the arm-run left to be run again whole. A request unanswered
    within its limit while its server lives is a hang (`g_hang`). An HTTP error or a broken stream from a live
    server ends the arm-run as a crash does (class O: no Xid)."""
    extra = ARMS[arm_base(arm)]
    n = arm_concurrency(arm)
    think = arm_thinks(arm)
    limit = REQUEST_LIMITS["all"] if REQUEST_LIMITS else REQUEST_TIMEOUT_DEFAULT
    timeout = REQUEST_TIMEOUT_DEFAULT if LOAD_PILOT else limit
    gate_clocks = zeroed_gate_clocks(CRASH_GATE)
    prompts = p_prompts_for(arm)
    res: dict = {"arm": arm, "repeat": rep, "block": BLOCK, "p_run": True, "resume": False,
                 "crash_gate": CRASH_GATE, "offsets_zeroed": gate_clocks, "concurrency": n, "think": think,
                 "ctx": arm_ctx(arm), "argv": None, "cpus_requested": arm_cpus(arm) or None,
                 "threads": int(THREADS) if THREADS else None, "gpu_before": nvidia_smi(),
                 "vram_temp_before": vram_temp(), "servers": [], "crashed": [], "rows": [], "unsent": [],
                 "left_for_retry": [], "unanswered": [], "queued": [t for t, _, _ in prompts]}
    mem_peak = PeakMemory().start() if LOAD_PILOT else None
    t_arm0 = time.perf_counter()
    log_path = OUT / "server_logs" / f"{arm}__rep{rep}__s1.log"
    inst = {"instance": 1, "server_log": str(log_path.relative_to(OUT)), "t_start_unix": time.time()}
    res["servers"].append(inst)
    check_driver()
    mem_before = gpu_mem_used_mib()
    proc = start_server(extra, log_path, args_of_arm=extra, cpus=arm_cpus(arm),
                        n_parallel=arm_own_concurrency(arm), arm_env=arm_env_of(arm),
                        server_bin=arm_server_bin(arm), model=arm_target(arm))
    inst.update(server_pid=proc.pid, argv=proc._cmd)  # type: ignore[attr-defined]
    res["argv"] = proc._cmd  # type: ignore[attr-defined]
    # the record's own list, so a hang's or a crash's record written mid-run holds every row so far
    rows: list[dict] = res["rows"]
    failed: list[dict] = []
    sent: list[dict] = []
    lock = threading.Lock()
    stop = threading.Event()
    phase, err = None, None
    pool = None
    ended = False
    try:
        try:
            inst["ready_s"] = wait_health(PORT, proc=proc)
            if LOAD_PILOT:
                inst["n_ready_s"] = inst["ready_s"]
            inst["ready_perf"] = time.perf_counter()
            inst["wall_offset"] = _wall_offset()
            props = server_props(PORT)
        except Exception as e:  # noqa: BLE001 - not ready, or exited before
            phase, err = "startup", e
        if phase is None:
            inst.update(server_identity=dict(server_identity(log_path), props=props),
                        server_lib_sha256=_server_lib_hashes(arm_server_bin(arm)),
                        server_mapped=_mapped_objects(proc.pid),
                        server_loaded_commit=server_identity(log_path).get("commit"),
                        server_env=_runtime_env(proc.pid), cpus_allowed=_cpus_allowed(proc.pid))
            pool = p_pool(n)

            def warm() -> dict:
                slot = P_LOCAL.slot
                t0 = time.perf_counter()
                try:
                    chat("You are concise.", "Warm up with a few sentences about the weather.", hardcap=False,
                         timeout=REQUEST_TIMEOUT_DEFAULT, stream=True, think=think, slot=slot)
                    return {"slot": slot, "ok": True, "t_start": t0, "t_end": time.perf_counter()}
                except Exception as e:  # noqa: BLE001
                    return {"slot": slot, "ok": False, "error": f"{type(e).__name__}: {e}",
                            "timeout": _is_timeout(e)}
            t_wu0 = time.perf_counter()
            # all N submitted before any returns: the pool starts a thread for each, so each holds its own slot
            got = [f.result() for f in [pool.submit(warm) for _ in range(n)]]
            slots = sorted(g["slot"] for g in got)
            # how many were in flight at once: a count, from the warm-ups' own windows
            inst["warmup"] = {"ok": all(g["ok"] for g in got) and slots == list(range(n)), "slots": slots,
                              "requests": n, "in_flight": max_client_requests_in_flight([g for g in got if g["ok"]])}
            if not all(g["ok"] for g in got):
                inst["warmup"]["errors"] = [g["error"] for g in got if not g["ok"]]
            if any(g.get("timeout") for g in got) and not server_exited(proc):
                hung, proc = proc, None
                pool.shutdown(wait=False, cancel_futures=True)
                g_hang(res, results, arm, rep, "__warmup__", 1, 1, hung, inst, rows, REQUEST_TIMEOUT_DEFAULT,
                       REQUEST_TIMEOUT_DEFAULT, t_wu0, mem_before)
            if not all(g["ok"] for g in got):
                phase, err = "warmup", RuntimeError("; ".join(inst["warmup"].get("errors") or []))
            elif LOAD_PILOT:
                inst["n_pilot"] = n_pilot_facts(proc.pid, think)
        if phase is None:
            why = n_warmup_problem(inst)
            if why:
                stopped, proc = proc, None
                pool.shutdown(wait=False, cancel_futures=True)
                inst["teardown"] = _g_stop(stopped, mem_before)
                p_finish_instance(arm, rep, inst, rows)
                _g_stop_run(res, "NO_WARMUP.json", {"arm": arm, "repeat": rep, "block": BLOCK, "tag": None,
                                                    "attempt": 1, "instance": 1, "why": why}, 6, results)
            q: "queue.Queue[int]" = queue.Queue()
            for i in range(len(prompts)):
                q.put(i)
            live = proc

            def work() -> None:
                # whatever ends a worker by an exception stops the others first, so none sends another request
                try:
                    send()
                except BaseException:
                    stop.set()
                    raise

            def send() -> None:
                slot = P_LOCAL.slot
                while not stop.is_set():
                    try:
                        i = q.get_nowait()
                    except queue.Empty:
                        return
                    tag, sysmsg, usermsg = prompts[i]
                    t_req0 = time.perf_counter()
                    with lock:
                        sent.append({"tag": tag, "slot": slot})
                    try:
                        r = chat(sysmsg, usermsg, hardcap=False, timeout=timeout, stream=True, think=think, slot=slot)
                    except StreamBroken as e:
                        # an HTTP error or a broken stream from a live server is one of Phase I's class O faults:
                        # in Phase P it ends the arm-run as a crash does, never a row that does not count. The
                        # other workers stop first: whether the server dies takes up to STREAM_EXIT_WAIT_S to tell
                        stop.set()
                        gone = stream_server_gone(live)
                        with lock:
                            failed.append({"tag": tag, "slot": slot, "kind": "crash", "t_req0": t_req0,
                                           "error": f"StreamBroken: {e}", "server_alive": not gone})
                        return
                    except Exception as e:  # noqa: BLE001
                        stop.set()
                        kind = "hang" if _is_timeout(e) and not server_exited(live) else "crash"
                        with lock:
                            failed.append({"tag": tag, "slot": slot, "kind": kind, "t_req0": t_req0,
                                           "error": f"{type(e).__name__}: {e}"})
                        return
                    r.update(tag=tag, slot=slot, think=think, concurrency=n, attempt=1, server_instance=1,
                             server_pid=live.pid, limit_s=limit, within_limit=r["wall_ms"] / 1000.0 <= limit,
                             offsets_zeroed=gate_clocks, crash_gate=CRASH_GATE, block=BLOCK, streamed=True,
                             since_ready_s=t_req0 - inst["ready_perf"])
                    if LOAD_PILOT:
                        r.update(r_collapse_facts(arm, r) if R_RUN or S_RUN or W_RUN else p_collapse_facts(r))
                    with lock:
                        rows.append(r)
                    if LOAD_PILOT:
                        print(f"    [{arm} rep{rep} slot {slot} {tag:18s}] {r['predicted_n']:>4d}tok "
                              f"{r.get('finish_reason')}", flush=True)
                    else:
                        _report(arm, rep, r)
            for f in [pool.submit(work) for _ in range(n)]:
                f.result()
            pool.shutdown(wait=True)
            pool = None
            res["unsent"] = [t for t, _, _ in prompts if t not in {x["tag"] for x in sent}]
            hangs = [f for f in failed if f["kind"] == "hang"]
            if hangs:
                h = hangs[0]
                hung, proc = proc, None
                g_hang(res, results, arm, rep, h["tag"], 1, 1, hung, inst, rows, limit, timeout, h["t_req0"],
                       mem_before, failed)
            if failed:
                phase, err = "request", RuntimeError(failed[0]["error"])
        if phase is not None:
            p_crash(res, results, arm, rep, proc, inst, rows, failed, sent, phase, err, mem_before)
            proc = None
        ended = True  # the arm-run reached its end, or its one crash
    finally:
        held = signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGINT, signal.SIGTERM})
        try:
            if pool is not None:
                pool.shutdown(wait=False, cancel_futures=True)
            if proc is not None:
                inst["teardown"] = stop_server(proc, baseline_mib=mem_before, **_t_headroom())
                proc = None
            if LOAD_PILOT and not ended and "server_log_sha256" not in inst:
                lp = OUT / inst["server_log"]
                if lp.is_file():
                    inst["server_log_lines_scrubbed"] = g_scrub_pilot_log(lp)
            if mem_peak is not None:
                res["load_pilot"] = {**mem_peak.stop(), "arm_run_s": time.perf_counter() - t_arm0,
                                     "peak_interval_s": PEAK_INTERVAL_S}
        finally:
            signal.pthread_sigmask(signal.SIG_SETMASK, held)
    if not res["crashed"]:
        inst["wall_offset_end"] = _wall_offset()
        p_finish_instance(arm, rep, inst, rows, failed)
    rows.sort(key=lambda r: r["t_start"])
    res["max_client_requests_in_flight"] = max_client_requests_in_flight(rows)
    res["aggregate"] = aggregate_rate(rows)
    # family F's measure: the rate while the server is full (analysis/d_report.py's own definition)
    res["full_load_window"] = _d_report().full_load_window(rows)
    res["gpu_after"] = nvidia_smi()
    res["vram_temp_after"] = vram_temp()
    res["server_pids"] = [s.get("server_pid") for s in res["servers"]]
    return res


def p_kernel_log_problem() -> str | None:
    """Phase P's preflight of the kernel log: None when BENCH_KERNEL_LOG_CMD reads it, else why not."""
    klog, kerr = read_kernel_log(time.time() - 60)
    if klog is None:
        return (f"BENCH_P_RUN=on needs a kernel log it can read, to class a crash: {KERNEL_LOG_CMD!r} "
                f"failed ({kerr})")
    return None


def p_crash(res: dict, results: list, arm: str, rep: int, proc, inst: dict, rows: list[dict], failed: list[dict],
            sent: list[dict], phase: str, err: BaseException, mem_before) -> None:
    """A Phase P crash, one event for its server instance: the server stopped, its log and kernel log read,
    each task in flight (launched, not finished) read for its n - 4 checkpoint, the exposure the
    prompt tokens of every request the log shows was sent after the warm-ups, the class by
    `p_crash_class`; the record written, then the crash gate run (a failure stops the run, exit 3)."""
    pid = proc.pid
    rc = server_returncode(proc)
    inst["teardown"] = _g_stop(proc, mem_before)
    inst["wall_offset_end"] = _wall_offset()
    lp = OUT / inst["server_log"]
    text = lp.read_text(errors="replace") if lp.is_file() else ""
    klog, kerr, xl = wait_xid_lines(pid, inst["t_start_unix"])
    codes = sorted({int(G_XID.search(x).group(1)) for x in xl}) if xl is not None else None
    tasks = p_finish_instance(arm, rep, inst, rows, failed)
    rt, ft = p_match_tasks(tasks, rows, failed)
    # whose request each task was: a slot's first task its warm-up, then the rows' and failed requests'
    owner: dict[int, str] = {}
    for s_ in {t["slot"] for t in tasks}:
        first = next(t for t in tasks if t["slot"] == s_)
        owner[first["task"]] = "__warmup__"
    for i, t in rt.items():
        owner[t["task"]] = rows[i]["tag"]
    for i, t in ft.items():
        owner[t["task"]] = failed[i]["tag"]
    # in flight: a task the log shows launched and not finished (no `stop processing` line), a warm-up's
    # included; a request the client sent that the log does not show is not in flight (the registration)
    in_flight = [{"task": t["task"], "slot": t["slot"], "tag": owner.get(t["task"]), "log_n_tokens": t["n_tokens"],
                  "n4_checkpoint": t["n_tokens"] is not None and (t["n_tokens"] - 4) in t["checkpoints"]}
                 for t in tasks if not t["released"]]
    # the client's side: each request that failed, and the task the log shows for it, if any
    client_in_flight = [{"tag": f["tag"], "slot": f["slot"], "error": f["error"],
                         "server_alive": f.get("server_alive"), "task": ft[i]["task"] if i in ft else None}
                        for i, f in enumerate(failed)]
    # every CUDA error line in full (the first 20), so the report can tell #33673's illegal memory access
    cuda_m = [ln.strip() for ln in text.splitlines() if P_CUDA_ERROR.search(ln)][:20]
    cuda = bool(cuda_m)
    # Phase I's other O faults: an HTTP error or a broken stream from a server that was still alive
    other = any(x.get("server_alive") for x in client_in_flight)
    cls = p_crash_class(codes, cuda, other, [x["n4_checkpoint"] for x in in_flight])
    warm = {s: True for s in range(arm_concurrency(arm))}
    after_warmup = []
    for t in tasks:
        if warm.pop(t["slot"], None):
            continue
        after_warmup.append(t)
    alloc = bool(G_ALLOC_FAIL.search(text))
    entry = {"arm": arm, "repeat": rep, "block": BLOCK, "server_instance": 1, "server_pid": pid, "phase": phase,
             "error": f"{type(err).__name__}: {err}", "returncode": rc, "class": cls, "xid_lines": xl,
             "xid_codes": codes, "kernel_log_read": klog is not None, "kernel_log_error": kerr,
             "cuda_error_line": cuda, "cuda_error_lines": cuda_m, "in_flight": in_flight,
             "client_in_flight": client_in_flight, "requests_sent": len(sent),
             "requests_logged": len(after_warmup),
             "exposure_prompt_tokens": sum(t["n_tokens"] or 0 for t in after_warmup),
             # sent and never logged: no count of their prompt tokens is in the log, so the report adds the
             # same arm's for the prompt from another arm-run (analysis/p_report.py `load`). Only a failed
             # request with no task: an answered row is the log's, whether or not a task was matched to it
             "sent_unlogged": [x["tag"] for x in client_in_flight if x["task"] is None],
             "alloc_failure": alloc,
             "load_failure": phase == "startup" and not alloc and not (codes and 109 in codes)}
    res["crashed"].append(entry)
    # the arm-run is run again whole: recorded once, never as each of its prompts
    res["left_for_retry"] = []
    res["run_again_whole"] = True
    print(f"    [{arm} rep{rep} s1 {'CRASH':18s}] {phase}, class {cls}, {len(in_flight)} in flight", flush=True)
    _g_write(res)
    if CRASH_GATE:
        gate = _g_gate(arm, rep, 1)
        entry["crash_gate"] = gate
        if gate.get("returncode") != 0:
            (OUT / "CRASH_GATE_FAILED").write_text(f"{arm} rep{rep} s1\n")
            _g_stop_run(res, "RUN_FAILED.json",
                        {"problems": [f"after {arm} rep{rep} crashed, {' '.join(CRASH_GATE)} failed "
                                      f"({gate.get('error') or 'exit ' + str(gate['returncode'])}), so the run "
                                      f"stopped"], "stopped_by_crash_gate": True,
                         "observed_arm_runs": len(results) + 1,
                         "completed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}, 3, results)


def g_hang(res, results, arm, rep, tag, attempt, k, proc, inst, inst_rows, limit, timeout, t_req0,
           mem_before, failed: list[dict] | None = None) -> None:
    """A hang: the server stopped, its log's facts read (a pilot's log scrubbed),
    its kernel log read, the crash gate run, HANG.json written; exit 4 (3, with
    CRASH_GATE_FAILED, if the gate fails). A pilot's HANG.json, which bench/run_d.sh
    copies to STOPPED.txt and its console, holds no time since the request or
    since the server was ready: the time to a timeout is a time."""
    now = time.perf_counter()
    pid = proc.pid
    inst["teardown"] = _g_stop(proc, mem_before)
    inst["wall_offset_end"] = _wall_offset()
    if P_RUN:
        # the failed requests too: each holds a slot's task, so the slots' counts match the log
        p_finish_instance(arm, rep, inst, inst_rows, failed or [])
    else:
        _g_finish_instance(arm, rep, inst, inst_rows)
    klog, kerr = read_kernel_log(inst["t_start_unix"] - 1)
    since = {"since_request_s": now - t_req0, "since_ready_s": now - inst["ready_perf"]}
    body = {"arm": arm, "repeat": rep, "block": BLOCK, "tag": tag, "attempt": attempt, "instance": k,
            "server_pid": pid, "limit_s": limit, "timeout_s": timeout,
            **({} if LOAD_PILOT else since),
            "xid_lines": xid_lines_for(klog, pid, inst["t_start_unix"], time.time()) if klog is not None else None,
            "kernel_log_error": kerr}
    print(f"    [{arm} rep{rep} s{k} {tag:18s}] HANG: unanswered after {timeout} s, the server alive", flush=True)
    res["hang"] = body
    _g_write(res)
    code = 4
    if CRASH_GATE:
        gate = _g_gate(arm, rep, k)
        body["crash_gate"] = gate
        if gate["returncode"] != 0:
            (OUT / "CRASH_GATE_FAILED").write_text(f"{arm} rep{rep} s{k} (hang)\n")
            code = 3
    _g_stop_run(res, "HANG.json", body, code, results)


def g_scrub_pilot_log(path: Path) -> int:
    """`scrub_pilot_log`, and then the lines a Phase G pilot also loses: the
    prompt's progress lines and the `n_gen = ..., tg = ...` line."""
    n = scrub_pilot_log(path)
    lines = path.read_text(errors="replace").splitlines(keepends=True)
    kept = [x for x in lines if not G_TIMING_LINE.search(x)]
    path.write_text("".join(kept))
    return n + len(lines) - len(kept)


P_PILOT_ROW = ("slot", "think", "concurrency", "collapse", "collapse_unit", "log_draft_accepted",
               "log_draft_generated")
# Phase Q's fields of every row, the run's and the pilot's (bench/Q_HARNESS.md, item 2)
Q_ROW = ("sampling", "draft_sampling", "q_round", "kn1_excluded", "kn1_why", "log_sampling")


def g_pilot_row(r: dict) -> dict:
    out = {k: r.get(k) for k in G_PILOT_ROW}
    out["drafted_any"] = bool(r.get("draft_n"))
    if STREAM:
        out.update(i_pilot_fields(r))
    if J_LONG:
        # Phase J: the window lengths, from 32 tokens to the response's own, whose end could not be
        # placed in its stream (empty when every one can), nothing timed
        s = r.get("stream") if isinstance(r.get("stream"), dict) else None
        final = ((s or {}).get("closing") or {}).get("timings")
        n = final.get("predicted_n") if isinstance(final, dict) else None
        out["j_unplaced"] = I_STREAM.unplaced(s.get("steps") or [], n) if s is not None else None
    if P_RUN:
        # Phase P: the request's slot and thinking state, the collapse detector's outcome and the task's
        # own draft counts, counts and text, nothing timed
        out.update({k: r.get(k) for k in P_PILOT_ROW})
    if Q_RUN:
        # Phase Q: the request's sampling and its server's draft sampling, and KN1's rule, nothing timed
        out.update({k: r.get(k) for k in Q_ROW})
    if MODEL_SUFFIX:
        # Phase M: whether the two files' baselines, and the two heads at each depth, give the
        # same text is recorded from the pilot; a hash of the text, nothing timed
        text = (r.get("reasoning_content") or "") + "\x00" + (r.get("content") or "")
        out["text_sha256"] = sha256_bytes(text.encode("utf-8"))
    return out


# Phase I's load pilot (bench/I_HARNESS.md, item 7): what a row keeps of its stream,
# counts and the checks' outcomes, no time, no rate and no ping count; and of each
# window whether the response reached it, whether its end was placed, and where
I_PILOT_ROW = ("streamed", "stream_ok", "stream_answered", "stream_error", "stream_problems", "chunks_timed",
               "chunks_untimed", "tokens_without_chunk", "n_steps", "text_sha256", "windows")
I_PILOT_WINDOW = ("w", "reached", "placed", "whole", "late_by", "end_n")


def i_pilot_fields(r: dict) -> dict:
    s = r.get("stream") if isinstance(r.get("stream"), dict) else None
    text = (r.get("reasoning_content") or "") + "\x00" + (r.get("content") or "")
    out = {"streamed": r.get("streamed"), "text_sha256": sha256_bytes(text.encode("utf-8")),
           "stream_ok": r.get("stream_ok"), "stream_answered": None, "stream_error": None, "stream_problems": None,
           "chunks_timed": None, "chunks_untimed": None, "tokens_without_chunk": None, "n_steps": None,
           "windows": None}
    if s is not None:
        out.update(stream_answered=s.get("answered"), stream_error=s.get("error"),
                   stream_problems=s.get("problems"), chunks_timed=s.get("chunks_timed"),
                   chunks_untimed=s.get("chunks_untimed"), tokens_without_chunk=s.get("tokens_without_chunk"),
                   n_steps=len(s.get("steps") or []),
                   windows=[{**{k: w.get(k) for k in I_PILOT_WINDOW if k != "end_n"},
                             "end_n": (w.get("end") or [None])[0]} for w in s.get("windows") or []])
    return out


def g_pilot_record(res: dict) -> dict:
    """What a Phase G load pilot keeps of an arm-run: LOAD_PILOT_KEEP's fields,
    rows of counts and prompt_ms, each instance's untimed facts, the crashes
    without their times, and the peak memory with the sampler's interval."""
    out = {k: res[k] for k in LOAD_PILOT_KEEP if k in res and k not in ("rows", "crashed", "load_pilot")}
    out.update(block=res.get("block"), resume=True, crash_gate=res.get("crash_gate"),
               offsets_zeroed=res.get("offsets_zeroed"), left_for_retry=res.get("left_for_retry"),
               unanswered=res.get("unanswered"), server_pids=res.get("server_pids"))
    if P_RUN:
        # Phase P: no resume, the arm's slots and thinking, its queue, and the counts of requests in flight
        # (the aggregate rate is a time, and a pilot keeps none)
        out.update({k: res.get(k) for k in ("p_run", "resume", "concurrency", "think", "queued", "unsent",
                                             "max_client_requests_in_flight", "run_again_whole")})
    out["rows"] = [g_pilot_row(r) for r in res.get("rows") or []]
    out["servers"] = []
    for s in res.get("servers") or []:
        x = {k: s[k] for k in G_PILOT_SERVER if k in s}
        if isinstance(s.get("teardown"), dict):
            x["teardown"] = {k: s["teardown"][k] for k in LOAD_PILOT_TEARDOWN if k in s["teardown"]}
        out["servers"].append(x)
    out["crashed"] = [{k: v for k, v in c.items() if k not in G_PILOT_CRASH_DROP} for c in res.get("crashed") or []]
    lp = res.get("load_pilot") or {}
    out["load_pilot"] = {"peak_mib": lp.get("peak_mib"), "peak_interval_s": lp.get("peak_interval_s"),
                         "arm_run_min": (round(lp["arm_run_s"] / 60) if lp.get("arm_run_s") is not None else None)}
    if "hang" in res:
        out["hang"] = {k: v for k, v in res["hang"].items() if k not in ("since_request_s", "since_ready_s")}
    return out


def validate_resume_run(out: Path, arms: list[str], repeats: int, results: list[dict],
                        queued: bool = False, expected: set | None = None) -> list[str]:
    """`validate_run` for arm-runs under BENCH_RESUME=on: every (arm, repeat) once,
    each instance's identity, teardown and log, every request answered (one
    left for retry, or unanswered in a pilot, is a problem), none not scheduled,
    and the files, each named as its contents say. `expected` names the (arm,
    repeat) pairs of a square whose repeats are not every arm's (Phase S's)."""
    problems: list[str] = []
    if expected is None:
        expected = {(a, r) for a in arms for r in range(repeats)}
    seen: dict = {}
    for res in results:
        key = (res.get("arm"), res.get("repeat"))
        seen[key] = seen.get(key, 0) + 1
    for key, n in sorted(seen.items(), key=lambda kv: (str(kv[0][0]), str(kv[0][1]))):
        if n > 1:
            problems.append(f"arm-run {key[0]} rep{key[1]} recorded {n} times")
    for a, r in sorted(expected - set(seen)):
        problems.append(f"arm-run {a} rep{r} missing from the results")
    for key in sorted(set(seen) - expected, key=lambda k: (str(k[0]), str(k[1]))):
        problems.append(f"arm-run {key[0]} rep{key[1]} was not scheduled")
    for res in results:
        arm, rep = res.get("arm"), res.get("repeat")
        if not isinstance(res.get("crashed"), list):
            problems.append(f"arm-run {arm} rep{rep}: its crashes are not a list, as BENCH_RESUME=on writes them")
        rows = res.get("rows") or []
        for s in res.get("servers") or []:
            k = s.get("instance")
            healthy = any(r.get("server_instance") == k for r in rows)
            problems += check_identity(arm, rep, s.get("server_identity") or {}, s.get("server_lib_sha256") or {},
                                       healthy=healthy, instance=k)
            td = s.get("teardown") or {}
            if not td.get("settled"):
                problems.append(f"arm-run {arm} rep{rep} instance {k}: the GPU held {td.get('mib_after')} MiB "
                                f"after teardown against {td.get('mib_before')} before the server started")
            if healthy:
                problems += log_problems({"arm": arm, "repeat": rep, "server_log_facts": s.get("server_log_facts"),
                                          "max_client_requests_in_flight":
                                              res.get("max_client_requests_in_flight") if queued else 1})
        for t in res.get("left_for_retry") or []:
            problems.append(f"arm-run {arm} rep{rep}: {t} was left for retry")
        for t in res.get("unanswered") or []:
            problems.append(f"arm-run {arm} rep{rep}: {t} was not answered in four attempts")
        got = [r.get("tag") for r in rows]
        # Phase P: an arm-run's own queue (a load pilot's MTP arms at N in flight send more than PROMPTS)
        want = set(res.get("queued") or []) if queued else {t for t, _, _ in PROMPTS}
        # a crashed Phase P arm-run is a problem of its own (`validate_p_run`), its rows partial
        crashed_p = queued and bool(res.get("crashed"))
        if not crashed_p and (sorted(got) != sorted(want - set(res.get("left_for_retry") or [])
                                                    - set(res.get("unanswered") or [])) or len(set(got)) != len(got)):
            problems.append(f"arm-run {arm} rep{rep}: its rows are {got}, not one for each request answered")
        for r in rows:
            # Phase I: a streamed request that was not answered, or broke the registration's rules
            if STREAM and r.get("streamed") and not r.get("stream_ok"):
                problems.append(f"arm-run {arm} rep{rep} prompt {r.get('tag')}: its stream does not count "
                                f"({(r.get('stream') or {}).get('error') or 'its rules'})")
            if not r.get("predicted_n"):
                problems.append(f"arm-run {arm} rep{rep} prompt {r.get('tag')} produced no tokens")
    return problems + run_files_problems(out, expected)


def arm_problems(arms: list[str]) -> list[str]:
    """Every reason the arm names cannot be run as they read, before any GPU work."""
    out = []
    for a in arms:
        if parse_arm(a) is None:
            hint = "".join(
                "" if not suf else
                f" (BENCH_{env}={suf!r}, so '<arm>{suf}' is accepted for any "
                f"known arm)"
                for env, suf in (("HARDCAP_SUFFIX", HARDCAP_SUFFIX),
                                 ("PIN_SUFFIX", PIN_SUFFIX), ("BIN_SUFFIX", BIN_SUFFIX)))
            out.append(f"unknown arm {a!r}{hint}; a name is <arm>[hard-cap suffix]"
                       f"[-c<N>, N 2 to {CONC_MAX}][pin suffix]{'[binary suffix]' if BIN_SUFFIX else ''}; "
                       f"known: {', '.join(ARMS)}")
    own = sorted(a for a in arms if parse_arm(a) and parse_arm(a)["concurrency"])
    if own:
        if CONCURRENCY != 1:
            out.append(f"BENCH_CONCURRENCY={CONCURRENCY} and {', '.join(own)} carry their "
                       f"own level: two sources of concurrency, and the arms without a "
                       f"suffix would not be the one-at-a-time server")
        if not PIN_SLOTS:
            out.append(f"{', '.join(own)} carry their own level and BENCH_PIN_SLOTS is "
                       f"off, so the arms without a suffix would open llama-server's "
                       f"default slots rather than one")
        if not re.fullmatch(r"[1-9][0-9]*", CTX):
            out.append(f"BENCH_CTX={CTX!r} is not a positive integer, and a -c<N> arm's "
                       f"context is N times it")
    # an arm's flags may set a common flag only where it replaces it in place
    # (OVERRIDABLE); anything else would reach the server twice
    for a in arms:
        if parse_arm(a) is None:
            continue
        both = sorted({f for f in ARMS[arm_base(a)] if re.match(r"--?[A-Za-z]", f)}
                      & {f for f in COMMON_ARGS if re.match(r"--?[A-Za-z]", f)} - set(OVERRIDABLE))
        if both:
            out.append(f"{a} sets {', '.join(both)}, which every arm's common flags set too")
            continue
        try:
            arm_server_cmd(a)
        except ValueError as e:
            out.append(f"{a}: {e}")
    # llama.cpp pads the context, and each sequence's share of it, to a multiple
    # of 256 (src/llama-context.cpp:395 and :401), and the slot check compares
    # the log's n_ctx_slot with BENCH_CTX: another value would fail every arm-run
    if (own or PIN_SLOTS) and CTX.isdigit() and int(CTX) % 256:
        out.append(f"BENCH_CTX={CTX} is not a multiple of 256, to which llama.cpp pads "
                   f"each slot's context; the log's n_ctx_slot would not be BENCH_CTX")
    out += g_problems(arms)
    out += h_problems(arms)
    out += i_problems(arms)
    out += m_problems(arms)
    out += j_problems(arms)
    out += k_problems(arms)
    out += n_problems(arms)
    return out


def n_problems(arms: list[str]) -> list[str]:
    """Phase N's settings (bench/N_HARNESS.md, item 2): Phase I's requests on one build and two
    model families, every arm on the build's binary and on one of the two files."""
    if not N_BUILD:
        return []
    if P_RUN:
        return p_problems(arms)
    if Q_RUN:
        return q_problems(arms)
    out = []
    if not STREAM or PROMPT_SET_NAME != "h100":
        out.append("BENCH_N_BUILD=on is Phase N's: BENCH_PROMPTS=h100 and BENCH_STREAM=on")
    if not RESUME:
        out.append("BENCH_N_BUILD=on needs BENCH_RESUME=on: the runner that warms up every server before its "
                   "first measured request and keeps a crash's kernel log")
    if os.path.realpath(SERVER) != os.path.realpath(ALT_SERVER):
        out.append(f"BENCH_N_BUILD=on runs one build: LLAMA_SERVER_BIN={SERVER} is not BENCH_ALT_SERVER_BIN")
    if os.path.realpath(ALT_MODEL) != os.path.realpath(TARGET):
        out.append("BENCH_N_BUILD=on: MODEL_TARGET and BENCH_ALT_MODEL both name the first model's file")
    if not os.path.isfile(ALT_MODEL2):
        out.append(f"BENCH_ALT_MODEL2={ALT_MODEL2!r} is not a file")
    elif os.path.realpath(ALT_MODEL2) == os.path.realpath(ALT_MODEL):
        out.append("BENCH_ALT_MODEL2 is BENCH_ALT_MODEL itself")
    neither = sorted(a for a in arms if parse_arm(a) and not (parse_arm(a).get("alt_model") or arm_is_model2(a)))
    if neither:
        out.append(f"BENCH_N_BUILD=on: every arm ends with {MODEL_SUFFIX} or {MODEL2_SUFFIX}, not "
                   f"{', '.join(neither)}")
    unstreamed = sorted(a for a in arms if parse_arm(a) and not arm_is_streamed(a))
    if unstreamed:
        out.append(f"BENCH_N_BUILD=on streams every arm: {', '.join(unstreamed)} would not be")
    if sum(1 for i in range(len(COMMON_ARGS) - 1) if COMMON_ARGS[i:i + 2] == MODEL2_DROP) != 1:
        out.append(f"the common argv does not hold {' '.join(MODEL2_DROP)} once, which the second model's arms "
                   f"run without")
    if not D2T_LOG:
        out.append("BENCH_N_BUILD=on needs BENCH_D2T_LOG, the line a server logs when it trims its draft vocabulary")
    return out


def q_problems(arms: list[str]) -> list[str]:
    """Phase Q's settings (bench/Q_HARNESS.md, item 2): Phase N's build, argv and Qwen4 file, every request
    streamed on the h100 prompts with resume, one at a time, thinking on, each arm Phase N's Qwen4 arm with
    Phase Q's suffixes; the common argv's draft sampling greedy, once; the registered hang; the design's arms
    and blocks. LLAMA_TRACE in the invocation's environment is refused as the runner loads, with Phase F's
    variables (GRAPH_ENV_NAMES), and reaches a server only from `arm_env_of`, in the load pilot."""
    out = []
    if not STREAM or PROMPT_SET_NAME != "h100":
        out.append("BENCH_Q_RUN=on is Phase Q's: BENCH_PROMPTS=h100 and BENCH_STREAM=on")
    if not RESUME:
        out.append("BENCH_Q_RUN=on needs BENCH_RESUME=on: Phase N's runner, which warms up every server before its "
                   "first measured request and resumes an arm-run after a crash")
    if not (PIN_SLOTS and CONCURRENCY == 1):
        out.append("BENCH_Q_RUN=on sends one request at a time on one slot: BENCH_PIN_SLOTS=on, BENCH_CONCURRENCY=1")
    if THINK != "on":
        out.append("BENCH_Q_RUN=on runs Phase N's requests, thinking on: BENCH_THINK=on")
    if os.path.realpath(ALT_SERVER) != os.path.realpath(SERVER):
        out.append(f"BENCH_Q_RUN=on runs one build: LLAMA_SERVER_BIN={SERVER} is not BENCH_ALT_SERVER_BIN")
    if os.path.realpath(ALT_MODEL) != os.path.realpath(TARGET):
        out.append("BENCH_Q_RUN=on: MODEL_TARGET and BENCH_ALT_MODEL both name Qwen4's file")
    for a in arms:
        p = parse_arm(a)
        if p is None:
            continue
        if not (p.get("alt_model") and p.get("alt_bin")):
            out.append(f"BENCH_Q_RUN=on: {a} is not Phase N's Qwen4 arm (ending {BIN_SUFFIX}{MODEL_SUFFIX}) "
                       f"with Phase Q's suffixes")
        if not arm_is_streamed(a):
            out.append(f"BENCH_Q_RUN=on streams every arm: {a} would not be")
        if p.get("hardcap") or p.get("alt_pin") or p.get("concurrency"):
            out.append(f"BENCH_Q_RUN=on: {a} carries a hard-cap, pin or concurrency suffix")
    at = [i for i in range(len(COMMON_ARGS) - 1) if COMMON_ARGS[i] == "--spec-draft-sampling"]
    if len(at) != 1 or COMMON_ARGS[at[0] + 1] != "greedy":
        out.append("the common argv does not hold `--spec-draft-sampling greedy` once, the value a -prob arm's "
                   "server replaces")
    q_hang = _q_plan().N.HANG_S
    if REQUEST_LIMITS != {"all": q_hang}:
        out.append(f"BENCH_Q_RUN=on: a request unanswered within {q_hang} s while its server lives is a hang, so "
                   f"BENCH_REQUEST_LIMITS=all:{q_hang}, not {_LIMITS_RAW or 'unset'}")
    if not LOAD_PILOT and ORDER_MODE == "williams":
        # the square: the registered design's arms and seed (a retry round's invocation, one arm-run in cyclic
        # order, carries the run's design and is not held to it)
        if not Q_DESIGN:
            out.append("BENCH_Q_RUN=on: the square names its design, BENCH_Q_DESIGN=8x8, 8x6 or 6x6")
        else:
            plan = _q_plan()
            want = list(plan.FALLBACK_ARMS if Q_DESIGN == "6x6" else plan.ARMS)
            if sorted(arms) != sorted(want):
                out.append(f"BENCH_Q_DESIGN={Q_DESIGN} runs {', '.join(want)}, not {', '.join(arms)}")
            if SCHEDULE_SEED != plan.Q.SEED:
                out.append(f"BENCH_Q_DESIGN={Q_DESIGN}: the square's seed is {plan.Q.SEED}, not {SCHEDULE_SEED}")
    if not LOAD_PILOT and not _Q_ROUND:
        out.append("BENCH_Q_RUN=on: a run's invocation names its round, BENCH_Q_ROUND=0 for the square, 1 or 2 "
                   "for a retry round")
    if LOAD_PILOT and (Q_DESIGN or Q_ROUND):
        out.append("a load pilot of BENCH_Q_RUN=on has no design and no retry round")
    if not LOAD_PILOT and Q_ROUND and ORDER_MODE == "williams":
        out.append(f"BENCH_Q_ROUND={Q_ROUND} is a retry round's, and the square is round 0")
    return out


P_NO_FLAGS = ("-kvu", "--kv-unified", "--kv-unified-per-slot")


def p_problems(arms: list[str]) -> list[str]:
    """Phase P's settings (bench/P_HARNESS.md, item 2): Phase N's build and Qwen4 file, every request
    streamed on the h100 prompts, no resume, one pinned slot at one in flight and N slots at N, no unified
    cache, each arm Phase N's Qwen4 arm with at most one Phase P suffix. Under BENCH_R_RUN=on the one file
    and the Qwen4 arm are Phase R's two files and twelve arms (`r_problems`); every other check stands."""
    out = []
    if not STREAM or PROMPT_SET_NAME != "h100":
        out.append("BENCH_P_RUN=on is Phase P's: BENCH_PROMPTS=h100 and BENCH_STREAM=on")
    if RESUME:
        out.append("BENCH_P_RUN=on runs without BENCH_RESUME: with an arm at two or four in flight in the run no "
                   "request is resumed, at any level, and a crashed arm-run is run again whole")
    if not (PIN_SLOTS and CONCURRENCY == 1):
        out.append("BENCH_P_RUN=on: an arm without -c<N> runs one slot (BENCH_PIN_SLOTS=on, BENCH_CONCURRENCY=1)")
    if THINK != "on":
        out.append("BENCH_P_RUN=on sets thinking per arm (-think0), never for the run: BENCH_THINK=on")
    if os.path.realpath(ALT_SERVER) != os.path.realpath(SERVER):
        out.append(f"BENCH_P_RUN=on runs one build: LLAMA_SERVER_BIN={SERVER} is not BENCH_ALT_SERVER_BIN")
    if not R_RUN and os.path.realpath(ALT_MODEL) != os.path.realpath(TARGET):
        out.append("BENCH_P_RUN=on: MODEL_TARGET and BENCH_ALT_MODEL both name Qwen4's file")
    for a in arms:
        p = parse_arm(a)
        if p is None:
            continue
        if not R_RUN and not (p.get("alt_model") and p.get("alt_bin")):
            out.append(f"BENCH_P_RUN=on: {a} is not Phase N's Qwen4 arm (ending {BIN_SUFFIX}{MODEL_SUFFIX}) "
                       f"with a Phase P suffix")
        if not arm_is_streamed(a):
            out.append(f"BENCH_P_RUN=on streams every arm: {a} would not be")
        if p.get("hardcap") or p.get("alt_pin"):
            out.append(f"BENCH_P_RUN=on: {a} carries a hard-cap or pin suffix")
    flags = [f.split("=", 1)[0] for f in COMMON_ARGS + SERVER_EXTRA]
    flags += [f.split("=", 1)[0] for a in arms if parse_arm(a) for f in ARMS[arm_base(a)]]
    bad = sorted(set(flags) & set(P_NO_FLAGS))
    if bad:
        out.append(f"BENCH_P_RUN=on runs a cache a slot: {', '.join(bad)} would unify it")
    known = set(G_ALL_TAGS)
    unknown = [t for t in P_PILOT_LONG if t not in known]
    if unknown:
        out.append(f"BENCH_P_PILOT_LONG names {', '.join(unknown)}, not in the prompt file")
    if len(set(P_PILOT_LONG)) != len(P_PILOT_LONG):
        out.append("BENCH_P_PILOT_LONG names a prompt twice")
    # Phase T's arms have one request in flight each, so its load pilot sends no further prompts
    if LOAD_PILOT and not P_PILOT_LONG and not (T_RUN or W_RUN):
        out.append("a load pilot of BENCH_P_RUN=on sends each MTP arm at N in flight BENCH_P_PILOT_LONG's prompts too")
    # the registered hang, in the run and in its load pilot alike (bench/run_d.sh passes the section's limit to
    # both; the pilot waits REQUEST_TIMEOUT_DEFAULT and records whether each request came within this one)
    hang = _p_predictions().HANG_S
    if REQUEST_LIMITS != {"all": hang}:
        out.append(f"BENCH_P_RUN=on: a request unanswered within {hang} s while its server lives is a hang, so "
                   f"BENCH_REQUEST_LIMITS=all:{hang}, not {_LIMITS_RAW or 'unset'}")
    if R_RUN:
        out += r_problems(arms)
    if S_RUN:
        out += s_problems(arms)
    if W_RUN:
        out += w_problems(arms)
    return out


def r_old_arm(arm: str) -> bool:
    """Whether the name is one of Phase R's three old-file arms, depth 1 at each condition."""
    R_ = _r_predictions()
    return arm in {R_.arm("old1", c) for c in R_.CONDITIONS}


def r_file_problems() -> list[str]:
    """Phase R's two files, where Phase P requires one: the old one, MODEL_TARGET, and the new one,
    BENCH_ALT_MODEL, are two files of one name, each in two splits, and the second splits are one file
    (one device and inode). Which file is which is their sha256's to say, which the driver checks."""
    try:
        old, new = target_files(TARGET), target_files(ALT_MODEL)
        if os.path.samefile(old[0], new[0]):
            return [f"BENCH_R_RUN=on: MODEL_TARGET is the old file and BENCH_ALT_MODEL the new one, and both "
                    f"are one file, {old[0]}"]
        out = []
        if os.path.basename(old[0]) != os.path.basename(new[0]):
            out.append(f"BENCH_R_RUN=on: the old and new files do not share a file name: {old[0]} and {new[0]}")
        if not (len(old) == len(new) == 2 and os.path.samefile(old[1], new[1])):
            out.append("BENCH_R_RUN=on: the new file's second split is not the old file's second split (one "
                       "device and inode)")
        return out
    except (SystemExit, OSError) as e:  # target_files exits on a missing split
        return [f"BENCH_R_RUN=on: the old and new files cannot be compared: {e}"]


def r_problems(arms: list[str]) -> list[str]:
    """Phase R's refusals (bench/R_HARNESS.md), in place of Phase P's one file and Qwen4 arm: the two files;
    each arm one of the twelve, the old-file arms on MODEL_TARGET and every other on BENCH_ALT_MODEL; and no
    thinking-on arm with one request in flight."""
    R_ = _r_predictions()
    out = r_file_problems()
    for a in arms:
        if parse_arm(a) is None:
            continue
        if a not in R_.ARMS:
            out.append(f"BENCH_R_RUN=on: {a} is not one of Phase R's {len(R_.ARMS)} arms")
        elif arm_target(a) != (TARGET if r_old_arm(a) else ALT_MODEL):
            out.append(f"BENCH_R_RUN=on: {a} would load {arm_target(a)}; an old-file arm loads MODEL_TARGET, "
                       f"every other arm BENCH_ALT_MODEL")
        if arm_thinks(a) and arm_concurrency(a) == 1:
            out.append(f"BENCH_R_RUN=on: {a} would think with one request in flight; Phase R runs thinking on "
                       f"only at two and four in flight")
    return out


def s_problems(arms: list[str]) -> list[str]:
    """Phase S's refusals (bench/S_HARNESS.md), beside Phase P's one file: each arm one of the sixteen; the
    run's prompt file Phase S's, and its load pilot's never that one. Under BENCH_V_RUN=on the same of Phase
    V's twenty arms and its file."""
    S_ = _v_square() if V_RUN else _s_predictions()
    who = "V" if V_RUN else "S"
    out = [f"BENCH_S_RUN=on: {a} is not one of Phase {who}'s {len(S_.ARMS)} arms"
           for a in arms if parse_arm(a) is not None and a not in S_.ARMS]
    if T_RUN:
        T_ = _t_predictions()
        out += [f"BENCH_T_RUN=on: {a} is not one of Phase T's {len(T_.ARMS)} arms"
                for a in arms if a in S_.ARMS and a not in T_.ARMS]
        # nothing here may ask for root on the borrowed host
        for name, got, want in (("BENCH_KERNEL_LOG_CMD", KERNEL_LOG_CMD, T_.KERNEL_LOG_CMD),
                                ("BENCH_CRASH_GATE", CRASH_GATE, shlex.split(T_.CRASH_GATE)),
                                ("BENCH_PIN_CPUS", PIN_CPUS, T_.SERVER_CPUS)):
            if got != want:
                out.append(f"BENCH_T_RUN=on: {name} is {got!r}, not Phase T's {want!r}")
    if LOAD_PILOT and H_FILE_SHA == S_.PROMPTS_SHA:
        out.append(f"BENCH_S_RUN=on: a load pilot reads Phase H's file: no prompt of {S_.PROMPTS} reaches a "
                   f"server before the run")
    if not LOAD_PILOT and H_FILE_SHA != S_.PROMPTS_SHA:
        out.append(f"BENCH_S_RUN=on: the run reads {S_.PROMPTS}, sha256 {S_.PROMPTS_SHA}, not a file of sha256 "
                   f"{H_FILE_SHA or 'none'}")
    return out


def w_problems(arms: list[str]) -> list[str]:
    """Phase W's refusals: each arm one of its seven; one repeat in the given order, a block's registered one; the
    second host's kernel log reader, crash gate and CPUs; the run's prompt file W's, and its load pilot's never
    that one."""
    W_ = _w_predictions()
    out = [f"BENCH_W_RUN=on: {a} is not one of Phase W's {len(W_.ARMS)} arms"
           for a in arms if parse_arm(a) is not None and a not in W_.ARMS]
    if (ORDER_MODE, REPEATS) != ("cyclic", 1):
        out.append(f"BENCH_W_RUN=on runs one repeat in the block's order, BENCH_ORDER=cyclic BENCH_REPEATS=1, not "
                   f"{ORDER_MODE} {REPEATS}")
    # nothing here may ask for root on the borrowed host
    for name, got, want in (("BENCH_KERNEL_LOG_CMD", KERNEL_LOG_CMD, W_.KERNEL_LOG_CMD),
                            ("BENCH_CRASH_GATE", CRASH_GATE, shlex.split(W_.CRASH_GATE)),
                            ("BENCH_PIN_CPUS", PIN_CPUS, W_.SERVER_CPUS)):
        if got != want:
            out.append(f"BENCH_W_RUN=on: {name} is {got!r}, not Phase W's {want!r}")
    if LOAD_PILOT and H_FILE_SHA == W_.PROMPTS_SHA:
        out.append(f"BENCH_W_RUN=on: a load pilot reads Phase H's file: no prompt of {W_.PROMPTS} reaches a "
                   f"server before the run")
    if not LOAD_PILOT and H_FILE_SHA != W_.PROMPTS_SHA:
        out.append(f"BENCH_W_RUN=on: the run reads {W_.PROMPTS}, sha256 {W_.PROMPTS_SHA}, not a file of sha256 "
                   f"{H_FILE_SHA or 'none'}")
    return out


def validate_p_run(out: Path, arms: list[str], repeats: int, results: list[dict],
                   expected: set | None = None) -> list[str]:
    """`validate_resume_run` for Phase P's arm-runs, each one server: every request queued answered once (a
    crashed arm-run is a problem, run again whole by the driver), the log's tasks per slot the record's, the
    warm-up's N requests one a slot, no unified cache."""
    problems = validate_resume_run(out, arms, repeats, results, queued=True, expected=expected)
    for res in results:
        arm, rep = res.get("arm"), res.get("repeat")
        n = arm_concurrency(arm) if parse_arm(str(arm)) else None
        for c in res.get("crashed") or []:
            problems.append(f"arm-run {arm} rep{rep} crashed ({c.get('phase')}, class {c.get('class')})")
        for s in res.get("servers") or []:
            for x in s.get("slot_problems") or []:
                problems.append(f"arm-run {arm} rep{rep}: {x}")
            if s.get("kv_unified") != "false":
                problems.append(f"arm-run {arm} rep{rep}: its log shows kv_unified {s.get('kv_unified')!r}, not 'false'")
            w = s.get("warmup") or {}
            if n is not None and w.get("slots") != list(range(n)):
                problems.append(f"arm-run {arm} rep{rep}: its warm-ups went to slots {w.get('slots')}, not one to each "
                                f"of the {n}")
            # the warm-ups were all in flight at once (in a load pilot, for an arm that sends no further prompts,
            # the registered reading of "its client reached N requests in flight")
            if n is not None and w.get("in_flight") != n:
                problems.append(f"arm-run {arm} rep{rep}: at most {w.get('in_flight')} of its {n} warm-ups were in "
                                f"flight at once")
        # a load pilot's arm that sends the further prompts: N in flight over its requests after the warm-up
        # (a run's arm-runs are held to it by `log_problems`)
        if n and n > 1 and parse_arm(str(arm)) and p_sends_long(str(arm)) \
                and res.get("max_client_requests_in_flight") != n:
            problems.append(f"arm-run {arm} rep{rep}: its pilot requests after the warm-up reached at most "
                            f"{res.get('max_client_requests_in_flight')} in flight, not {n}")
        for r in res.get("rows") or []:
            if r.get("think") is not arm_thinks(str(arm)):
                problems.append(f"arm-run {arm} rep{rep} prompt {r.get('tag')}: sent with thinking "
                                f"{'on' if r.get('think') else 'off'}")
    return problems


def k_problems(arms: list[str]) -> list[str]:
    """Phase K's settings (bench/K_HARNESS.md, item 7): Phase M's requests on the new file alone,
    not streamed, one at a time, under the zeroed crash gate with the block's limit, a driver,
    the sampler's directory and the run's."""
    if K_LIMIT is None:
        return []
    out = []
    if PROMPT_SET_NAME != "h100" or STREAM or not RESUME or CONCURRENCY != 1:
        out.append("BENCH_K_LIMIT runs Phase M's requests: BENCH_PROMPTS=h100, BENCH_RESUME=on, not streamed, "
                   "one at a time")
    if not MODEL_SUFFIX or os.path.realpath(ALT_MODEL) != os.path.realpath(TARGET):
        out.append("BENCH_K_LIMIT runs the new file alone: BENCH_ALT_MODEL and MODEL_TARGET both name it")
    off = sorted(a for a in arms if parse_arm(a) and not (parse_arm(a) or {}).get("alt_model"))
    if off:
        out.append(f"BENCH_K_LIMIT runs the new file alone: {', '.join(off)} would not load it")
    gate_ok = zeroed_gate_clocks(CRASH_GATE) is not None
    if not gate_ok:
        out.append(f"BENCH_K_LIMIT={K_LIMIT}: the crash gate must be `bash bench/gpu_state.sh --expect-zeroed "
                   f"GMAX,MMAX --limit {K_LIMIT}`, not {' '.join(CRASH_GATE)!r}")
    driver_ok = DRIVER_PID is not None
    if not driver_ok:
        out.append("BENCH_K_LIMIT needs BENCH_DRIVER_PID, the driver that restores the limit")
    if not K_SAMPLER or not (Path(K_SAMPLER) / "marks.fifo").exists():
        out.append(f"BENCH_K_SAMPLER={K_SAMPLER!r} is not a running sampler's directory (no marks.fifo)")
    if not K_RUN or not Path(K_RUN).is_dir():
        out.append(f"BENCH_K_RUN={K_RUN!r} is not the run's directory")
    if K_SETTLE_FROM is not None and LOAD_PILOT:
        out.append("the load pilot does not settle the card: BENCH_K_SETTLE_FROM with BENCH_LOAD_PILOT=on")
    return out


# ---- Phase K: the limit, the marks and the settling ---------------------------------------
K_POWER = ["python3", "bench/k_power.py"]


def k_marks():
    """bench/k_marks.py, loaded once, beside this file."""
    global K_MARKS_MOD
    if K_MARKS_MOD is None:
        spec = importlib.util.spec_from_file_location("k_marks", Path(__file__).resolve().parent / "k_marks.py")
        K_MARKS_MOD = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(K_MARKS_MOD)
    return K_MARKS_MOD


K_READ_TRIES = 3            # a reading that could not be made is made again, at most this often


def k_limit_read(label: str) -> dict:
    """The three readings of the limit, through bench/k_power.py, into the run's power.txt:
    {"label", "t", "ok", "returncode", "line", "failed_reads"}; t is CLOCK_MONOTONIC before the read.
    A reading that could not be made (k_power.py's exit 3, a timeout, a command that did not run) is
    made again a second later, K_READ_TRIES times in all; a reading of another limit (exit 1) is not.
    The failed reads are kept: an arm-run with one does not count (analysis/k_report.py)."""
    failed = []
    for _ in range(K_READ_TRIES):
        t = time.monotonic()
        try:
            r = subprocess.run([*K_POWER, "read", str(K_LIMIT), "--run", K_RUN, "--label", label],
                               capture_output=True, text=True, timeout=120)
            rc, text = r.returncode, (r.stdout + r.stderr).strip()
        except Exception as e:  # noqa: BLE001 - a read that cannot run is a read that failed
            rc, text = None, f"{type(e).__name__}: {e}"
        if rc in (0, 1):
            break
        failed.append({"t": t, "returncode": rc, "line": text})
        time.sleep(1.0)
    return {"label": label, "t": t, "ok": rc == 0 and not failed, "returncode": rc, "line": text,
            "failed_reads": failed}


def k_limit_stop(kr: dict, res: dict, results: list) -> None:
    """A reading of the limit that is not the block's in all three readings stops the run at once
    (LIMIT_CHANGED.json, exit 3): a limit changed under the run (the boot service's 450 W, a hand)
    is not left to the next block's check. The window's record is written first."""
    # a reading of another limit, or one that could not be made after its tries; a reading made on
    # a later try leaves the arm-run without its count, and the run goes on
    bad = [x for x in kr["limit_reads"] if x.get("returncode") != 0]
    if not bad:
        return
    k_write(kr)
    print(f"    [{kr['arm']} rep{kr['repeat']} {'LIMIT':13s}] {bad[0]['label']}: {bad[0]['line']}", flush=True)
    _g_stop_run(res, "LIMIT_CHANGED.json", {"arm": kr["arm"], "repeat": kr["repeat"], "block": BLOCK,
                                            "limit": K_LIMIT, "reads": bad}, 3, results)


def k_label(arm: str, rep: int, end: str) -> str:
    return f"{OUT.name}__{arm}__rep{rep}__{end}"


def k_mark(arm: str, rep: int, end: str) -> dict:
    r = k_marks().send(K_SAMPLER, k_label(arm, rep, end))
    print(f"    [{arm} rep{rep} {'MARK ' + end:13s}] {'confirmed' if r['confirmed'] else r['why']}", flush=True)
    return r


def k_temps(path: Path, lo: float) -> list[tuple[float, float]]:
    """(t, temperature) of every row of the sampler's state.csv at or after lo with a temperature."""
    out = []
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return out
    head = lines[0].split(",") if lines else []
    if "t" not in head or "temp_c" not in head:
        return out
    it, ic = head.index("t"), head.index("temp_c")
    for ln in lines[1:]:
        f = ln.split(",")
        try:
            t, c = float(f[it]), float(f[ic])
        except (IndexError, ValueError):
            continue
        if t >= lo:
            out.append((t, c))
    return out


def k_settled(temps: list[tuple[float, float]], now: float, first: float | None, rule) -> tuple[bool, dict]:
    """The settling's rule at `now`: the last SPAN seconds lie wholly after the settling's first
    request was sent (`first`), the sampler's 1 s record covers them with no gap above GAP (its
    first row within GAP of the span's start, its last within GAP of now), and the most and the
    least of its temperatures over them differ by at most C. (settled, what was read)."""
    c_max, span, _, gap, _ = rule
    win = [(t, c) for t, c in temps if now - span <= t <= now]
    covered = (bool(win) and win[0][0] - (now - span) <= gap and now - win[-1][0] <= gap
               and all(b[0] - a[0] <= gap for a, b in zip(win, win[1:])))
    moved = (max(c for _, c in win) - min(c for _, c in win)) if win else None
    after = first is not None and now - span >= first
    ok = after and covered and moved is not None and moved <= c_max
    return ok, {"rows": len(win), "covered": covered, "moved_c": moved, "after_first_request": after}


def k_settle(arm: str, rep: int, k: int, hardcap: bool, streamed: bool) -> tuple[dict, BaseException | None]:
    """After a change of the limit, before the first mark, on the warmed-up server: Phase H's prompts
    in the file's order, one at a time, their responses kept apart and not analysed, until the rule
    holds (checked between requests, so a request in flight always returns first) or CAP seconds
    have passed since this settling's first request (each attempt after a crash its own). (the
    settling's record, the error that ended it or None)."""
    rule, since = K_SETTLE, K_SETTLE_FROM
    state = Path(K_SAMPLER) / "state.csv"
    rec = {"from": since, "rule": list(rule), "instance": k, "rows": [], "settled": False, "capped": False,
           "error": None, "first_request": None}
    start = time.monotonic()
    rec["started_after_s"] = start - since
    first = k_temps(state, since)
    rec["temp_at_change"] = first[0][1] if first else None
    j = 0
    while True:
        now = time.monotonic()
        ok, seen = k_settled(k_temps(state, since), now, rec["first_request"], rule)
        if ok or (rec["first_request"] is not None and now - rec["first_request"] >= rule[2]):
            rec.update(settled=ok, capped=not ok, ended_after_s=now - since, last=seen,
                       ended_after_first_s=None if rec["first_request"] is None else now - rec["first_request"])
            break
        tag, sysmsg, usermsg = H_ALL_PROMPTS[j % len(H_ALL_PROMPTS)]
        t_send = time.monotonic()
        if rec["first_request"] is None:
            rec["first_request"] = t_send
        try:
            r = chat(sysmsg, usermsg, hardcap=hardcap, timeout=G_META.get(tag, {}).get("limit_s",
                                                                                       REQUEST_TIMEOUT_DEFAULT),
                     stream=streamed)
        except Exception as e:  # noqa: BLE001 - its caller decides: a hang, or a crash at the first request
            rec.update(error=f"{type(e).__name__}: {e}", error_tag=tag, ended_after_s=time.monotonic() - since)
            return rec, e
        rec["rows"].append({"tag": tag, "predicted_n": r.get("predicted_n"), "finish_reason": r.get("finish_reason"),
                            "t_send": t_send, "t_recv": time.monotonic()})
        j += 1
    temps = k_temps(state, since)
    rec["temp_at_end"] = temps[-1][1] if temps else None
    win = [c for t, c in temps if t >= time.monotonic() - rule[1]]
    rec["temp_span_c"] = [min(win), max(win)] if win else None
    print(f"    [{arm} rep{rep} s{k} {'SETTLING':13s}] {len(rec['rows'])} requests, "
          f"{'settled' if rec['settled'] else 'stopped at its cap'} after {rec['ended_after_s']:.0f} s", flush=True)
    return rec, None



def k_settle_crash(arm: str, rep: int, k: int, proc, inst: dict, mem_before, phase: str, err, kr: dict,
                   res: dict, results: list) -> None:
    """A crash while the card settles (its server's start, its warm-up or a settling request): kept by
    limit, arm and class in the window's record, outside the crash rule and outside the arm-run's
    crashes; the server stopped, its kernel log read, the block's crash gate run (a failure stops
    the run, as after any crash); the caller then starts a server again, warms it up and settles
    again, at most RESTARTS times (BENCH_K_SETTLE's last number, analysis/k2_predictions.py's
    SETTLE_RESTARTS): the crash after them stops the run as Phase M's load failure does
    (LOAD_STOPPED.json, exit 5)."""
    pid, rc = proc.pid, server_returncode(proc)
    kr["stops"].append({"instance": k, "t": time.monotonic(), "why": f"settling {phase}"})
    inst["teardown"] = _g_stop(proc, mem_before)
    kr["limit_reads"].append(k_limit_read(f"{OUT.name} {arm} rep{rep} s{k} after its stop"))
    k_limit_stop(kr, res, results)
    klog, kerr, xl = wait_xid_lines(pid, inst["t_start_unix"])
    codes = sorted({int(G_XID.search(x).group(1)) for x in xl}) if xl is not None else None
    entry = {"limit": K_LIMIT, "arm": arm, "repeat": rep, "block": BLOCK, "instance": k, "server_pid": pid,
             "phase": phase, "error": f"{type(err).__name__}: {err}", "returncode": rc,
             "class": crash_class(codes, False), "xid_lines": xl, "xid_codes": codes,
             "kernel_log_read": klog is not None, "kernel_log_error": kerr}
    kr["settling_crashes"].append(entry)
    print(f"    [{arm} rep{rep} s{k} {'SETTLING':13s}] CRASH ({phase}, class {entry['class']}): "
          f"{type(err).__name__}", flush=True)
    inst["wall_offset_end"] = _wall_offset()
    _g_finish_instance(arm, rep, inst, [])
    k_write(kr)
    if CRASH_GATE:
        gate = _g_gate(arm, rep, k)
        entry["crash_gate"] = gate
        k_write(kr)
        if gate.get("returncode") != 0:
            (OUT / "CRASH_GATE_FAILED").write_text(f"{arm} rep{rep} s{k} (settling)\n")
            _g_stop_run(res, "RUN_FAILED.json",
                        {"problems": [f"after {arm} rep{rep} instance {k} crashed while the card settled, "
                                      f"{' '.join(CRASH_GATE)} failed, so the run stopped"],
                         "stopped_by_crash_gate": True, "observed_arm_runs": len(results) + 1,
                         "completed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}, 3, results)
    if len(kr["settling_crashes"]) > K_SETTLE[4]:
        _g_stop_run(res, "LOAD_STOPPED.json",
                    {"arm": arm, "repeat": rep, "block": BLOCK, "limit": K_LIMIT, "tag": "__settling__",
                     "attempts": [{"attempt": i + 1, **{x: c.get(x) for x in ("instance", "phase", "class", "error")}}
                                  for i, c in enumerate(kr["settling_crashes"])]}, 5, results)


def k_write(kr: dict) -> None:
    d = OUT / "k"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{kr['arm']}__rep{kr['repeat']}.json").write_text(json.dumps(kr, indent=2) + "\n")


# the flags that set llama-server's batch or ubatch size, in any spelling
UB_FLAGS = ("-ub", "--ubatch-size", "-b", "--batch-size")
# the crash gate of a run whose offsets were zeroed (bench/run_d.sh, item 7)
ZEROED_GATE = re.compile(r"[0-9]{3,5},[0-9]{3,5}")


def zeroed_gate_clocks(gate: list[str]) -> str | None:
    """GMAX,MMAX when the crash gate is `bash bench/gpu_state.sh --expect-zeroed
    GMAX,MMAX`, exactly, or, under BENCH_K_LIMIT, the same with `--limit` and that
    limit after it (Phase K: the gate reads the enforced limit too); None for any
    other gate."""
    tail = [] if K_LIMIT is None else ["--limit", str(K_LIMIT)]
    if len(gate) == 4 + len(tail) and gate[:3] == ["bash", "bench/gpu_state.sh", "--expect-zeroed"] \
            and ZEROED_GATE.fullmatch(gate[3]) and gate[4:] == tail:
        return gate[3]
    return None


def g_problems(arms: list[str]) -> list[str]:
    """Phase G's settings (bench/G_HARNESS.md, items 12, 13 and 14), and what
    BENCH_RESUME and the load pilot's list need."""
    out = []
    if RESUME and (CONCURRENCY != 1 or any(arm_own_concurrency(a) for a in arms if parse_arm(a))):
        out.append("BENCH_RESUME=on resends a request on a new server, one request at a time: "
                   "it needs one in flight")
    if PROMPT_SET_NAME != "longctx":
        return out
    if KV != "f16":
        out.append(f"BENCH_PROMPTS=longctx runs the target's K/V at f16, not BENCH_KV={KV}")
    if CTX not in G_TOP:
        out.append(f"BENCH_PROMPTS=longctx: BENCH_CTX={CTX} is not one of {', '.join(G_TOP)}")
    if not RESUME:
        out.append("BENCH_PROMPTS=longctx needs BENCH_RESUME=on")
    if not (PIN_SLOTS and CONCURRENCY == 1) or any(arm_own_concurrency(a) for a in arms if parse_arm(a)):
        out.append("BENCH_PROMPTS=longctx runs one slot, one request at a time: BENCH_PIN_SLOTS=on, "
                   "BENCH_CONCURRENCY=1 and no -c<N> arm")
    ub = sorted({a.split("=", 1)[0] for a in SERVER_EXTRA} & set(UB_FLAGS))
    if ub:
        out.append(f"BENCH_PROMPTS=longctx runs at the default -ub and -b; BENCH_SERVER_EXTRA sets {', '.join(ub)}")
    if _LV not in ("4", "5"):
        out.append("BENCH_PROMPTS=longctx needs -lv 4 or above (BENCH_LOG_VERBOSITY=4), where the "
                   "`created context checkpoint` line is printed")
    if zeroed_gate_clocks(CRASH_GATE) is None:
        out.append(f"BENCH_PROMPTS=longctx runs with both clock offsets at 0: the crash gate must be "
                   f"`bash bench/gpu_state.sh --expect-zeroed GMAX,MMAX`, not {' '.join(CRASH_GATE)!r}")
    if DRIVER_PID is None:
        out.append("BENCH_PROMPTS=longctx needs BENCH_DRIVER_PID, the driver that restores the offsets")
    if LOAD_PILOT and G_PILOT_SET != PILOT_SET_OF:
        out.append(f"a load pilot of BENCH_PROMPTS=longctx sends BENCH_PILOT_SET={PILOT_SET_OF}'s list")
    if G_PILOT_SET and not LOAD_PILOT:
        out.append("BENCH_PILOT_SET is the load pilot's list: it needs BENCH_LOAD_PILOT=on")
    return out


def h_problems(arms: list[str]) -> list[str]:
    """Phase H's settings (bench/H_HARNESS.md, item 6): Phase G's per-request
    machinery at Phase A's argv, and each binary the record's."""
    if PROMPT_SET_NAME != "h100":
        return []
    out = []
    if KV != "q8_0" or CTX != "16384":
        out.append(f"BENCH_PROMPTS=h100 runs Phase A's argv: BENCH_KV=q8_0 at BENCH_CTX=16384, not {KV} at {CTX}")
    # Phase P's own branch (`p_problems`): no resume, and its -c<N> arms
    if not RESUME and not P_RUN:
        out.append("BENCH_PROMPTS=h100 needs BENCH_RESUME=on")
    if not P_RUN and (not (PIN_SLOTS and CONCURRENCY == 1) or any(arm_own_concurrency(a) for a in arms if parse_arm(a))):
        out.append("BENCH_PROMPTS=h100 runs one slot, one request at a time: BENCH_PIN_SLOTS=on, "
                   "BENCH_CONCURRENCY=1 and no -c<N> arm")
    ub = sorted({a.split("=", 1)[0] for a in SERVER_EXTRA} & set(UB_FLAGS))
    if ub:
        out.append(f"BENCH_PROMPTS=h100 runs Phase A's argv, at the default -ub and -b; BENCH_SERVER_EXTRA sets "
                   f"{', '.join(ub)}")
    if _LV not in ("4", "5"):
        out.append("BENCH_PROMPTS=h100 needs -lv 4 or above (BENCH_LOG_VERBOSITY=4), where the "
                   "`created context checkpoint` line the crash class reads is printed")
    if THINK != "on":
        out.append("BENCH_PROMPTS=h100 sends no chat_template_kwargs: thinking at the template's default, BENCH_THINK=on")
    # Phase T never sets the offsets: its gate, which `s_problems` requires, reads them as 0 through NVML
    t_gate = (T_RUN or W_RUN) and CRASH_GATE == shlex.split(_second_host().CRASH_GATE)
    if not zeroed_gate_clocks(CRASH_GATE) and not t_gate:
        out.append(f"BENCH_PROMPTS=h100 runs with both clock offsets at 0: the crash gate must be "
                   f"`bash bench/gpu_state.sh --expect-zeroed GMAX,MMAX`, not {' '.join(CRASH_GATE)!r}")
    if not DRIVER_PID:
        out.append("BENCH_PROMPTS=h100 needs BENCH_DRIVER_PID, the driver that restores the offsets")
    if LOAD_PILOT and G_ONLY_TAGS:
        out.append("a load pilot of BENCH_PROMPTS=h100 sends the first two prompts, not BENCH_ONLY_TAGS")
    # each binary the record's: an arm whose suffix names one build never runs the other's
    for name, got, b in (("LLAMA_SERVER_BIN", SERVER, H_STOCK_BUILD), ("BENCH_ALT_SERVER_BIN", ALT_SERVER, H_ALT_BUILD)):
        if os.path.realpath(got) != os.path.realpath(H_EXPECT[b]["server"]):
            out.append(f"{name}={got} is not the {b} build's llama-server, {H_EXPECT[b]['server']} (bench/h_builds.py)")
    return out


def i_problems(arms: list[str]) -> list[str]:
    """Phase I's settings (bench/I_HARNESS.md, item 8): h100's at 2,048 tokens, every
    arm on the alternate build, the requests streamed but the -nostream arm's."""
    if not STREAM or PROMPT_SET_NAME != "h100":
        return []
    out = []
    if MAX_TOKENS != 2048:
        out.append(f"BENCH_STREAM=on is Phase I's, whose requests send max_tokens 2048, not BENCH_MAX_TOKENS={MAX_TOKENS}")
    if LOGPROBS:
        out.append("BENCH_STREAM=on sends no logprobs: BENCH_LOGPROBS=off")
    if CACHE_PROMPT != "off":
        out.append(f"BENCH_STREAM=on sends cache_prompt false: BENCH_CACHE_PROMPT=off, not {CACHE_PROMPT}")
    if IGNORE_EOS or HARDCAP_SUFFIX:
        out.append("BENCH_STREAM=on: a response ends when the model stops or at 2,048 tokens, no hard cap")
    if NOSTREAM_SUFFIX != "-nostream":
        out.append(f"BENCH_STREAM=on: the arm whose requests are not streamed ends with -nostream "
                   f"(analysis/d_report.py), so BENCH_NOSTREAM_SUFFIX=-nostream, not {NOSTREAM_SUFFIX!r}")
    stock = sorted(a for a in arms if parse_arm(a) and not arm_is_alt_bin(a))
    if stock:
        out.append(f"BENCH_STREAM=on runs the #33778 build alone: {', '.join(stock)} would run on the stock build")
    # the revision of 2026-12-12: every arm loads the new file (bench/I_HARNESS.md, R2)
    old_file = sorted(a for a in arms if MODEL_SUFFIX and parse_arm(a) and not parse_arm(a).get("alt_model")
                      and not arm_is_model2(a))
    only = "runs the new file alone"
    if R_RUN:
        # Phase R streams its three old-file arms on MODEL_TARGET (`r_problems` holds every arm to its file)
        old_file = [a for a in old_file if not r_old_arm(a)]
        only = "and BENCH_R_RUN=on loads the old file in Phase R's old-file arms alone"
    if old_file:
        out.append(f"BENCH_STREAM=on with BENCH_MODEL_SUFFIX {only}: {', '.join(old_file)} would "
                   f"load MODEL_TARGET")
    return out


def j_problems(arms: list[str]) -> list[str]:
    """Phase J's settings (bench/J_HARNESS.md, item 2): Phase G's long prompts at 512
    tokens, thinking on, no logprobs and cache_prompt false, streamed but the -nostream
    arm's, every arm on the #33778 build, an arm ending with -mtp1207 on the new file and
    every other on the old one, whose second splits are one file (the same inode), and
    each binary the record's."""
    if not J_LONG:
        return []
    out = []
    if MAX_TOKENS != 512:
        out.append(f"Phase J's requests send max_tokens 512, not BENCH_MAX_TOKENS={MAX_TOKENS}")
    if LOGPROBS:
        out.append("Phase J sends no logprobs: BENCH_LOGPROBS=off")
    if CACHE_PROMPT != "off":
        out.append(f"Phase J sends cache_prompt false: BENCH_CACHE_PROMPT=off, not {CACHE_PROMPT}")
    if IGNORE_EOS or HARDCAP_SUFFIX:
        out.append("Phase J: a response ends when the model stops or at 512 tokens, no hard cap")
    if THINK != "on":
        out.append("Phase J sends no chat_template_kwargs: thinking at the template's default, BENCH_THINK=on")
    if NOSTREAM_SUFFIX != "-nostream":
        out.append(f"Phase J: the arm whose requests are not streamed ends with -nostream, not "
                   f"BENCH_NOSTREAM_SUFFIX={NOSTREAM_SUFFIX!r}")
    if MODEL_SUFFIX != "-mtp1207":
        out.append(f"Phase J: an arm on the new file ends with -mtp1207, not BENCH_MODEL_SUFFIX={MODEL_SUFFIX!r}")
    stock_arms = sorted(a for a in arms if parse_arm(a) and not arm_is_alt_bin(a))
    if stock_arms:
        out.append(f"Phase J runs the #33778 build alone: {', '.join(stock_arms)} would run on the stock build")
    for var, path, bld in (("LLAMA_SERVER_BIN", SERVER, H_STOCK_BUILD), ("BENCH_ALT_SERVER_BIN", ALT_SERVER, H_ALT_BUILD)):
        if os.path.realpath(path) != os.path.realpath(H_EXPECT[bld]["server"]):
            out.append(f"{var}={path} is not the {bld} build's llama-server, {H_EXPECT[bld]['server']} "
                       f"(bench/h_builds.py)")
    # the new file's directory holds the old file's second split as a hard link: one inode
    try:
        old2, new2 = target_files(TARGET)[1:], target_files(ALT_MODEL)[1:]
        same = len(old2) == len(new2) == 1 and os.path.samefile(old2[0], new2[0])
    except (SystemExit, OSError, IndexError):
        same = False
    if not same:
        out.append("Phase J: the new file's second split is not the old file's second split (one device and "
                   "inode), the hard link its arms open")
    return out


def m_problems(arms: list[str]) -> list[str]:
    """Phase M's settings (bench/M_HARNESS.md, item 3): h100's at 512 tokens, not
    streamed, every arm on the alternate build, the second file a split whose
    files all exist and differ from MODEL_TARGET's first."""
    if not MODEL_SUFFIX:
        return []
    out = []
    # Phase I's revision streams at 2,048 tokens, which i_problems holds it to
    if MAX_TOKENS != 512 and not STREAM:
        out.append(f"BENCH_MODEL_SUFFIX is Phase M's, whose requests send max_tokens 512, not "
                   f"BENCH_MAX_TOKENS={MAX_TOKENS}")
    if LOGPROBS:
        out.append("BENCH_MODEL_SUFFIX is Phase M's, which sends no logprobs: BENCH_LOGPROBS=off")
    if CACHE_PROMPT != "off":
        out.append(f"BENCH_MODEL_SUFFIX is Phase M's, which sends cache_prompt false: BENCH_CACHE_PROMPT=off, "
                   f"not {CACHE_PROMPT}")
    if IGNORE_EOS or HARDCAP_SUFFIX:
        out.append("BENCH_MODEL_SUFFIX: a response ends when the model stops or at 512 tokens, no hard cap")
    on_stock = sorted(a for a in arms if parse_arm(a) and not arm_is_alt_bin(a))
    if on_stock:
        out.append(f"BENCH_MODEL_SUFFIX runs the #33778 build alone: {', '.join(on_stock)} would run on the stock "
                   f"build")
    if not re.search(r"-00001-of-\d{5}\.gguf$", ALT_MODEL):
        out.append(f"BENCH_ALT_MODEL={ALT_MODEL!r} is not the first file of a split GGUF")
    elif os.path.realpath(ALT_MODEL) == os.path.realpath(TARGET) and K_LIMIT is None and not N_BUILD:
        # Phase K runs the new file alone and needs no other: MODEL_TARGET names it too (k_problems)
        out.append(f"BENCH_ALT_MODEL={ALT_MODEL!r} is MODEL_TARGET itself")
    else:
        m = re.search(r"-(\d{5})-of-(\d{5})\.gguf$", ALT_MODEL)
        files = [f"{ALT_MODEL[:m.start()]}-{i:05d}-of-{m.group(2)}.gguf" for i in range(1, int(m.group(2)) + 1)]
        missing = [f for f in files if not os.path.isfile(f)]
        if missing:
            out.append(f"BENCH_ALT_MODEL is split into {m.group(2)} files and these are missing: {missing}")
    return out


def files_hashed_once(paths: list[str], known: list[dict]) -> list[dict]:
    """Phase M: path and sha256 of each file, a file that is a hard link to one in
    `known` (the same device and inode) taking that one's hash; the second model
    file's directory holds the first's second split as such a link."""
    by_inode = {}
    for x in known:
        try:
            st = os.stat(x["path"])
            by_inode[(st.st_dev, st.st_ino)] = x["sha256"]
        except (OSError, KeyError):
            pass
    out = []
    for f in paths:
        st = os.stat(f)
        h = by_inode.get((st.st_dev, st.st_ino)) or sha256(f)
        by_inode[(st.st_dev, st.st_ino)] = h
        out.append({"path": f, "sha256": h})
    return out


def h_binary_problems() -> list[str]:
    """Phase H, before any server starts: each build's llama-server and the
    libraries beside it have their record's sha256."""
    out = []
    for b in (H_STOCK_BUILD, H_ALT_BUILD):
        x = H_EXPECT[b]
        try:
            got = sha256(x["server"])
        except OSError as e:
            got = f"unreadable ({e})"
        if got != x["server_sha256"]:
            out.append(f"the {b} build's {x['server']} has sha256 {got}, not its record's {x['server_sha256']}")
        if _server_lib_hashes(x["server"]) != x["lib_sha256"]:
            out.append(f"the libraries beside the {b} build's {x['server']} are not its record's")
    return out


def validate_run(out: Path, arms: list[str], repeats: int,
                 results: list[dict]) -> list[str]:
    """Return every reason this directory is not a complete, self-consistent run.

    Checks the exact (arm, repeat) Cartesian product, not a count: N*R files can
    be reached with one arm run twice and another not at all.
    """
    problems: list[str] = []
    expected = {(a, r) for a in arms for r in range(repeats)}

    seen: dict[tuple[str, int], int] = {}
    for res in results:
        key = (res.get("arm"), res.get("repeat"))
        seen[key] = seen.get(key, 0) + 1
    for key, n in sorted(seen.items(), key=lambda kv: (str(kv[0][0]), str(kv[0][1]))):
        if n > 1:
            problems.append(f"arm-run {key[0]} rep{key[1]} recorded {n} times")
    for a, r in sorted(expected - set(seen)):
        problems.append(f"arm-run {a} rep{r} missing from the results")
    for key in sorted(set(seen) - expected, key=lambda k: (str(k[0]), str(k[1]))):
        problems.append(f"arm-run {key[0]} rep{key[1]} was not scheduled")

    for res in results:
        arm, rep = res.get("arm"), res.get("repeat")
        problems += check_identity(arm, rep, res.get("server_identity") or {},
                                   res.get("server_lib_sha256") or {},
                                   healthy=bool(res.get("rows"))
                                   and not res.get("crashed"))
        td = res.get("teardown") or {}
        if not td.get("settled"):
            problems.append(f"arm-run {arm} rep{rep}: the GPU held "
                            f"{td.get('mib_after')} MiB {td.get('wait_s')}s after "
                            f"teardown against {td.get('mib_before')} before the "
                            f"server started, so the next arm sized itself "
                            f"against a stale reading")
        if isinstance(res.get("crashed"), list):
            # a list is BENCH_RESUME's (validate_resume_run), never this reader's
            problems.append(f"arm-run {arm} rep{rep}: its crashes are a list, which only "
                            f"BENCH_RESUME=on writes")
            continue
        if res.get("crashed"):
            c = res["crashed"]
            problems.append(f"arm-run {arm} rep{rep} crashed at "
                            f"{c.get('tag')}: {c.get('error')}")
            continue
        problems += log_problems(res)
        rows = res.get("rows") or []
        if len(rows) != len(PROMPTS):
            problems.append(f"arm-run {arm} rep{rep} has {len(rows)} prompt rows, "
                            f"expected {len(PROMPTS)}")
        got = {row.get("tag") for row in rows}
        want = {t for t, _, _ in PROMPTS}
        if got != want:
            problems.append(f"arm-run {arm} rep{rep} prompt tags differ: "
                            f"missing {sorted(want - got)}, extra {sorted(got - want)}")
        for row in rows:
            if not row.get("predicted_n"):
                problems.append(f"arm-run {arm} rep{rep} prompt {row.get('tag')} "
                                f"produced no tokens")
            elif ((IGNORE_EOS or arm_is_hardcap(str(arm)))
                  and row["predicted_n"] != MAX_TOKENS):
                problems.append(f"arm-run {arm} rep{rep} prompt {row.get('tag')} "
                                f"generated {row['predicted_n']} tokens under a "
                                f"hard cap; the point of the cap is that the arm "
                                f"generates exactly {MAX_TOKENS}")

    return problems + run_files_problems(out, expected)


def run_files_problems(out: Path, expected: set) -> list[str]:
    """The arm-run files of a run directory: each one's name agrees with its
    contents, and each scheduled arm-run's was written (validate_run's and
    validate_resume_run's)."""
    problems: list[str] = []
    # A file whose name disagrees with its contents makes every per-arm glob a
    # lie, and no count-based check can see it.
    for f in sorted(out.glob("*__rep*.json")):
        stem = f.name[:-len(".json")]
        f_arm, _, f_rep = stem.rpartition("__rep")
        try:
            body = json.loads(f.read_text(encoding="utf-8"))
        except Exception as e:                       # noqa: BLE001 - report, not raise
            problems.append(f"{f.name} is not readable JSON: {e}")
            continue
        if body.get("arm") != f_arm or str(body.get("repeat")) != f_rep:
            problems.append(f"{f.name} contains arm={body.get('arm')!r} "
                            f"repeat={body.get('repeat')!r}")
    on_disk = {f.name for f in out.glob("*__rep*.json")}
    for a, r in sorted(expected):
        if f"{a}__rep{r}.json" not in on_disk:
            problems.append(f"{a}__rep{r}.json was not written")
    return problems


def _term_is_an_interrupt(signum, _frame) -> None:
    raise KeyboardInterrupt(f"signal {signum}")


def main() -> None:
    # A TERM ends this process at once by default, and the server it started is
    # in a session of its own (`os.setsid`), so it would be left answering on the
    # port with the card busy and no record saying so. As an interrupt it unwinds
    # through `run_arm`'s `finally`, which stops the server with both signals
    # blocked, so a second one cannot interrupt the teardown. SIGINT is left as
    # it was given: a driver starts this in the background, where the shell has
    # it ignored, and stops it with TERM alone.
    signal.signal(signal.SIGTERM, _term_is_an_interrupt)
    missing = [n for n, v in (("LLAMA_SERVER_BIN", SERVER), ("MODEL_TARGET", TARGET)) if not v]
    if missing:
        sys.exit(f"set {', '.join(missing)}")
    if ORDER_MODE == "mirrored" and REPEATS % 2 == 1:
        sys.exit(f"BENCH_ORDER=mirrored with BENCH_REPEATS={REPEATS} is not balanced: "
                 f"the arm order runs forward/reverse/forward and the first arm never "
                 f"leaves position 1 on the odd repeats. Use an even repeat count, or "
                 f"BENCH_ORDER=latin.")
    # A directory that already holds results will be globbed by the analysis as
    # if it belonged to this run. Refuse rather than mix two runs together.
    stale = sorted(OUT.glob("*__rep*.json")) if OUT.exists() else []
    if stale:
        sys.exit(f"BENCH_OUT={OUT} already contains {len(stale)} arm-run files "
                 f"(e.g. {stale[0].name}). Refusing to write into it: the analysis "
                 f"cannot tell the two runs apart. Use a fresh directory.")
    wanted = os.environ.get("BENCH_ARMS")
    arms = [a.strip() for a in wanted.split(",")] if wanted else list(ARMS)
    refused = arm_problems(arms)
    if refused:
        sys.exit("; ".join(refused))
    # Phase P: a crash is classed from the kernel log, so a run (its load pilot included) whose kernel log
    # cannot be read is refused before any server starts
    if P_RUN and (why := p_kernel_log_problem()):
        sys.exit(why)
    # Phase H: both builds' binaries and libraries are their record's before any server starts
    if H_BUILDS and (refused := h_binary_problems()):
        sys.exit("; ".join(refused))
    # A real arm named `<other><suffix>` reads two ways: as itself, or as the
    # capped twin of `<other>`. `arm_is_hardcap` resolves it deterministically -
    # the real arm wins - and that resolution is deliberate and tested. What was
    # missing is that the run's own record never said a choice had been made, so
    # a reader of the manifest could not tell which arm answered. Refusing the
    # configuration outright would break `BENCH_HARDCAP_SUFFIX=-kvfp16`, which
    # is a real arm suffix in this table and nothing to do with capping.
    AMBIGUOUS_ARMS = sorted(a for a in arms
                            if a in ARMS and (
                                (HARDCAP_SUFFIX and a.endswith(HARDCAP_SUFFIX)
                                 and a[:-len(HARDCAP_SUFFIX)] in ARMS)
                                or ((m := re.fullmatch(r"(.+)-c[1-9][0-9]*", a))
                                    and parse_arm(m.group(1)) is not None)))
    if AMBIGUOUS_ARMS:
        print(f"  note: {', '.join(AMBIGUOUS_ARMS)} are real arms whose names "
              f"also read as an arm with a suffix; each runs as ITSELF, and "
              f"the manifest records that under `ambiguous_arms`.", flush=True)
    # A global BENCH_POLL and an arm whose own flags carry `--poll` would both
    # reach argv. llama.cpp takes the last one, and the record would name the
    # other: a manifest that says poll 50 for a server that ran at 0. Refused
    # rather than resolved, because the resolution would be invisible.
    _poll_arms = sorted(a for a in arms
                        if {"--poll", "--poll-batch"} & set(ARMS.get(arm_base(a), [])))
    if POLL and _poll_arms:
        sys.exit(f"BENCH_POLL={POLL} is set and these arms carry --poll in their "
                 f"own flags: {', '.join(_poll_arms)}. argv would hold it twice and the "
                 f"recorded value would be whichever this runner wrote rather than "
                 f"the one the server used. Set one or the other.")
    dupes = sorted({a for a in arms if arms.count(a) > 1})
    if dupes:
        # Two entries write the same `<arm>__rep<n>.json`, so the second
        # silently overwrites the first and half the GPU time is discarded.
        # validate_run catches it after the fact; this catches it before.
        sys.exit(f"BENCH_ARMS repeats {', '.join(dupes)}; each arm may appear once")
    if any("{DRAFT}" in x for a in arms for x in ARMS[arm_base(a)]) and not DRAFT:
        sys.exit("set MODEL_DRAFT for the draft arms")
    if any("{MTP}" in x for a in arms for x in ARMS[arm_base(a)]) and not MTP:
        sys.exit("set MODEL_MTP for the MTP arms")
    if any("{DFLASH}" in x for a in arms for x in ARMS[arm_base(a)]) and not DFLASH:
        sys.exit("set MODEL_DFLASH for the DFlash arms")

    # Build and validate the block schedule before the first server starts, so a
    # schedule that cannot deliver what BENCH_ORDER promises costs zero GPU time.
    global SCHEDULE
    SCHEDULE = build_schedule(arms, REPEATS, ORDER_MODE)

    OUT.mkdir(parents=True, exist_ok=True)
    # Each split hashed once. The first is also `target_sha256`, the field every
    # earlier manifest carried.
    TARGET_FILES_AT_START = [{"path": f, "sha256": sha256(f)} for f in target_files(TARGET)]
    # Phase M: the second file's splits, a hard link to one of the first's hashed once
    ALT_FILES_AT_START = files_hashed_once(target_files(ALT_MODEL), TARGET_FILES_AT_START) if MODEL_SUFFIX else None
    manifest = {
        "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "host": os.uname().nodename,
        "gpu_env": GPU,
        # Phase H's are maps by build (bench/h_builds.py's names); every other run's are as they were
        "server_bin": SERVER if not H_BUILDS else {H_STOCK_BUILD: SERVER, H_ALT_BUILD: ALT_SERVER},
        "server_sha256": sha256(SERVER) if not H_BUILDS else {H_STOCK_BUILD: sha256(SERVER),
                                                                 H_ALT_BUILD: sha256(ALT_SERVER)},
        # `llama-server` is a ~18 kB launcher; the server logic lives in the
        # shared objects beside it, and the launcher is byte-identical between a
        # stock build and one with instrumentation compiled in. Hashing only the
        # launcher records nothing about the code that answered the requests, so
        # every shared object in the same directory is hashed too.
        "server_lib_sha256": _server_lib_hashes() if not H_BUILDS else {
            H_STOCK_BUILD: _server_lib_hashes(SERVER), H_ALT_BUILD: _server_lib_hashes(ALT_SERVER)},
        # The INVOCATION's setting, BENCH_POLL and BENCH_CPU_STRICT. An arm that
        # carries its own `--poll` shows it under `arms` below, and each arm-run
        # records the value its server's argv actually held.
        "poll": int(POLL) if POLL else None,
        "cpu_strict": int(CPU_STRICT) if CPU_STRICT else None,
        # Per-arm server environment, `ARM_ENV`, for the arms in this run.
        "arm_env": {a: arm_env_of(a) for a in arms if arm_env_of(a)},
        # Phase F's load pilot: GRAPH_DEBUG_ENV added to every arm's server, at -lv 5
        "graph_debug": GRAPH_DEBUG,
        "target": TARGET, "target_sha256": TARGET_FILES_AT_START[0]["sha256"],
        "target_files": TARGET_FILES_AT_START,
        "engram": ENGRAM,
        "draft": DRAFT or None,
        "draft_sha256": sha256(DRAFT) if DRAFT else None,
        "draft_bytes": os.path.getsize(DRAFT) if DRAFT else None,
        "port": PORT,
        "load_pilot": LOAD_PILOT,
        "crash_gate": CRASH_GATE,
        "dflash": DFLASH or None,
        "mtp": MTP or None,
        "dflash_sha256": sha256(DFLASH) if DFLASH else None,
        "mtp_sha256": sha256(MTP) if MTP else None,
        "common_args": COMMON_ARGS,
        "flavor": FLAVOR,
        "arms": {a: ARMS[arm_base(a)] for a in arms},
        "hardcap_suffix": HARDCAP_SUFFIX or None,
        "pin_suffix": PIN_SUFFIX or None,
        "pin_cpus": PIN_CPUS or None,
        "pin_alt_cpus": PIN_ALT_CPUS or None,
        "pin_arms": ({a: arm_cpus(a) for a in arms}
                     if (PIN_CPUS or PIN_ALT_CPUS) else {}),
        "threads": int(THREADS) if THREADS else None,
        "hardcap_arms": sorted(a for a in arms if arm_is_hardcap(a)),
        # Per arm: requests in flight, the -c its server gets, and the
        # speculative type whose start its log must show. `arm_names` is how
        # each name resolved into its base and suffixes.
        "arm_concurrency": {a: arm_concurrency(a) for a in arms},
        "arm_ctx": {a: arm_ctx(a) for a in arms},
        "arm_spec_type": {a: arm_spec_type(a) for a in arms},
        "arm_names": {a: parse_arm(a) for a in arms},
        # arms that read both ways under the suffix; each ran as itself
        "ambiguous_arms": AMBIGUOUS_ARMS,
        "repeats": REPEATS, "max_tokens": MAX_TOKENS,
        **request_options(),
        # Phase Q: no one sampling for the run; each arm's is `arm_sampling`
        "temperature": None if Q_RUN else 0.0, "seed": None if Q_RUN else 42,
        "think": THINK, "think_env": _THINK_RAW, "ignore_eos": IGNORE_EOS,
        "concurrency": CONCURRENCY, "fit": FIT, "ctx": CTX,
        "runner_sha256": runner_sha256(),
        "harness_tree_sha": harness_tree_sha(),
        "prompt_set_sha256": prompt_set_sha256(),
        "expect_commit": EXPECT_COMMIT or None,
        "expect_lib_sha256": EXPECT_LIB or None,
        "order_mode": ORDER_MODE,
        "schedule": SCHEDULE,
        "schedule_position_counts": position_counts(SCHEDULE) if SCHEDULE else {},
        "schedule_is_position_balanced": bool(SCHEDULE) and is_position_balanced(
            position_counts(SCHEDULE)),
        # Three separate facts, because a schedule can have the first and not
        # the second, and run V3 did: every arm visited every position exactly
        # once while every capped arm followed its own uncapped twin.
        "schedule_first_order_carryover_balanced":
            bool(SCHEDULE) and is_carryover_balanced(SCHEDULE, arms),
        "schedule_randomized": ORDER_MODE == "williams",
        "schedule_seed": SCHEDULE_SEED if ORDER_MODE == "williams" else None,
        "schedule_carryover_counts": carryover_counts(SCHEDULE) if SCHEDULE else {},
        "prompt_set": PROMPT_SET_NAME, "n_prompts": len(PROMPTS),
        "prompt_tags": [t for t, _, _ in PROMPTS],
        # Phase G's settings, recorded only where they apply: other runs' manifests stay as they were
        **({"kv": KV, "resume": RESUME, "prompt_manifest_sha256": G_MANIFEST_SHA,
            "prompt_meta": G_META, "registered_tags": G_ALL_TAGS, "only_tags": G_ONLY_TAGS or None,
            "pilot_set": G_PILOT_SET or None, "block": BLOCK, "request_limits": REQUEST_LIMITS,
            "request_timeout_s": REQUEST_TIMEOUT_DEFAULT if LOAD_PILOT else None,
            "offsets_zeroed": zeroed_gate_clocks(CRASH_GATE), "driver_pid": DRIVER_PID,
            "kernel_log_cmd": KERNEL_LOG_CMD, "xid_wait_s": XID_WAIT_S,
            "peak_interval_s": PEAK_INTERVAL_S if LOAD_PILOT else None}
           if PROMPT_SET_NAME == "longctx" or RESUME else {}),
        # Phase H: the prompt file, each arm's binary and build, and what each build must be
        **({"prompt_file": PROMPT_FILE_REL, "prompt_file_sha256": H_FILE_SHA} if PROMPT_SET_NAME == "h100" else {}),
        **({"bin_suffix": BIN_SUFFIX,
            "arm_build": {a: arm_build(a) for a in arms}, "arm_server_bin": {a: arm_server_bin(a) for a in arms},
            "build_record": {"path": H_RECORD_REL, "sha256": H_RECORD_SHA},
            "build_expect": {b: {"commit": x["commit"], "server_sha256": x["server_sha256"],
                                 "lib_sha256": x["lib_sha256"]} for b, x in H_EXPECT.items()},
            "build_tree": H_BUILDS[H_ALT_BUILD].get("tree")}
           if H_BUILDS else {}),
        # Phase M: the second model file, its splits' sha256, and which file each arm loads
        **({"model_suffix": MODEL_SUFFIX, "alt_target": ALT_MODEL, "alt_target_files": ALT_FILES_AT_START,
            "arm_target": {a: arm_target(a) for a in arms}}
           if MODEL_SUFFIX else {}),
        # Phase N: the second model's file, what its arms run without, and each file's architecture
        **({"n_build": True, "model2_suffix": MODEL2_SUFFIX, "alt_target2": ALT_MODEL2,
            "alt_target2_files": [{"path": ALT_MODEL2, "sha256": sha256(ALT_MODEL2)}],
            "model2_drop": MODEL2_DROP, "arm_arch": {a: arm_arch(a) for a in arms}, "d2t_log": D2T_LOG}
           if N_BUILD and not P_RUN and not Q_RUN else {}),
        # Phase Q: each arm's sampling, seed and draft sampling, the design, the round, and whether the load
        # pilot's servers get LLAMA_TRACE (each one's environment is `arm_env`'s, above)
        **({"q_run": True, "q_design": Q_DESIGN or None, "q_round": Q_ROUND,
            "arm_sampling": {a: q_sampling(a) for a in arms},
            "arm_draft_sampling": {a: parse_arm(a).get("draft_sampling") for a in arms},
            "llama_trace": bool(LOAD_PILOT)}
           if Q_RUN else {}),
        # Phase P: Qwen4's file alone, each arm's slots and thinking, no resume; and, as Phase G's block
        # records them under resume, the zeroed clocks, the kernel log it classes a crash from, and the block
        **({"p_run": True, "arm_concurrency": {a: arm_own_concurrency(a) for a in arms},
            "arm_think": {a: arm_thinks(a) for a in arms}, "p_pilot_long": list(P_PILOT_LONG),
            "offsets_zeroed": zeroed_gate_clocks(CRASH_GATE), "kernel_log_cmd": KERNEL_LOG_CMD,
            "xid_wait_s": XID_WAIT_S, "block": BLOCK, "driver_pid": DRIVER_PID, "only_tags": G_ONLY_TAGS or None,
            "pilot_set": G_PILOT_SET or None, "request_limits": REQUEST_LIMITS,
            "request_timeout_s": REQUEST_TIMEOUT_DEFAULT if LOAD_PILOT else None}
           if P_RUN else {}),
        # Phase R: the registered sub-blocks, each with the arm before its first (bench/R_HARNESS.md)
        **({"r_run": True, "r_sub_blocks": _r_predictions().schedule()} if R_RUN else {}),
        # Phase S: the same of its sub-blocks (bench/S_HARNESS.md)
        **({"s_run": True, "s_sub_blocks": _s_square().schedule()} if S_RUN else {}),
        # Phase V: its sub-blocks are the s_sub_blocks above
        **({"v_run": True} if V_RUN else {}),
        # Phase T: the same of its own, and no host name in the record of a borrowed host
        **({"t_run": True, "host": "<host>"} if T_RUN else {}),
        # Phase W: the block, and no host name
        **({"w_run": True, "w_block": BLOCK, "host": "<host>"} if W_RUN else {}),
        # Phase I: which arms stream, what every request adds, and where the client ran
        **({"stream": True, "nostream_suffix": NOSTREAM_SUFFIX or None,
            "arm_streamed": {a: arm_is_streamed(a) for a in arms},
            "request_body": {"streamed": {"stream": True, "stream_options": {"include_usage": True},
                                          "timings_per_token": True},
                             "not_streamed": {"stream": False} if J_LONG else {"stream": False,
                                                                              "timings_per_token": True}},
            "stream_exit_wait_s": STREAM_EXIT_WAIT_S,
            "client_cpus": sorted(os.sched_getaffinity(0))}
           if STREAM else {}),
        # Phase K: the block's limit, the sampler's directory, and the settling's change and rule
        **({"k": {"limit": K_LIMIT, "sampler": K_SAMPLER, "run": K_RUN, "settle_from": K_SETTLE_FROM,
                  "settle": list(K_SETTLE) if K_SETTLE else None, "mark_wait_s": k_marks().MARK_WAIT_S}}
           if K_LIMIT is not None else {}),
        "fit_target": FIT_TARGET or None,
        "ordering": {
            "latin": "cyclic rotation, validated position-balanced before the run",
            "cyclic": "cyclic rotation; NOT position-balanced and not claimed to be",
            "mirrored": "arm order reversed on odd repeats; balanced only for even repeats",
            "williams": "Williams square, randomised row order: every arm in "
                        "every position exactly once AND every arm preceded by "
                        "every other exactly once within a repeat",
        }[ORDER_MODE],
        # Phase R's square is not that: the balance is within a condition's sub-blocks
        **({"ordering": "Phase R's sub-blocks: one repeat is a super-block, one Williams-square row of each "
                        "condition's four arms; balanced within each condition's sub-blocks, not within a repeat"}
           if R_RUN and ORDER_MODE == "williams" else {}),
        **({"ordering": "Phase S's sub-blocks: one repeat is a super-block, one Williams-square row of c2's "
                        "arms, of c4's and of one condition's at one in flight, whose record carries its "
                        "condition's sub-block; balanced within each condition's sub-blocks, not within a repeat"}
           if S_RUN and ORDER_MODE == "williams" else {}),
        **({"ordering": _t_predictions().ORDERING} if T_RUN and ORDER_MODE == "williams" else {}),
        **({"ordering": _w_predictions().ORDERING} if W_RUN else {}),
        "gpu_fields": GPU_FIELDS,
        "nvidia_smi": nvidia_smi(),
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    record_launcher(OUT)
    print(json.dumps({k: v for k, v in manifest.items() if k != "arms"}, indent=2))

    results = []
    for rep in range(REPEATS):
        # Arm position is confounded with time unless it is balanced. Reversing
        # the list on odd repeats - what this called "ABBA" - only balances when
        # the repeat count is even, and with three repeats it runs
        # forward/reverse/forward, leaving the first arm at positions 1, N, 1.
        #
        #   latin     rotate by the repeat index. Each arm occupies `repeats`
        #             distinct positions, advancing uniformly; with repeats == N
        #             it is a full cyclic Latin square. This is the default.
        #   cyclic    the same rotation when repeats != N, where it cannot be
        #             position-balanced. Named separately so the manifest never
        #             claims a balance the schedule does not have.
        #   mirrored  the old forward/reverse alternation, kept for continuity
        #             with runs A-R. Rejected for odd repeats, where it is not
        #             balanced at all.
        order = SCHEDULE[rep]
        print(f"\n=== repeat {rep}  order: {' -> '.join(order)} ===", flush=True)
        for arm in order:
            if P_RUN:
                # in Phase S's square a repeat is a super-block, and a record's index its arm's sub-block
                k = s_sub_block(arm, rep) if S_RUN and ORDER_MODE == "williams" else rep
                try:
                    res = run_arm_p(arm, k, results)
                except DriverGone as e:
                    (OUT / "DRIVER_GONE.json").write_text(json.dumps(
                        {"arm": arm, "repeat": k, "reason": str(e)}, indent=2) + "\n")
                    print(f"\n=== RUN STOPPED: {e} ===", flush=True)
                    sys.exit(6)
                # every crash already ran the crash gate (p_crash), so none runs here
                results.append(g_pilot_record(res) if LOAD_PILOT else res)
                _g_record_path(arm, k).write_text(record_json(results[-1]) + "\n")
                continue
            if RESUME:
                # Phase G: every crash already ran the crash gate, so none runs here
                try:
                    res = run_arm_resume(arm, rep, results)
                except DriverGone as e:
                    (OUT / "DRIVER_GONE.json").write_text(json.dumps(
                        {"arm": arm, "repeat": rep, "reason": str(e)}, indent=2) + "\n")
                    print(f"\n=== RUN STOPPED: {e} ===", flush=True)
                    sys.exit(6)
                rec = g_pilot_record(res) if LOAD_PILOT else res
                results.append(rec)
                _g_record_path(arm, rep).write_text(record_json(rec) + "\n")
                continue
            res = run_arm(arm, rep)
            res["teardown"] = TEARDOWN.get((arm, rep))
            # after stop_server, so the file is complete and closed
            _lp = OUT / str(res.get("server_log") or "")
            # read from the closed log: whether the given speculative type
            # started, and the slot layout the server reported
            res["server_log_facts"] = log_facts_of(res)
            _f = res["server_log_facts"]
            print(f"    [{arm} rep{rep} {'LOG':13s}] spec type {_f['spec_type_given']}: "
                  f"started {_f['spec_started']}; n_slots {_f['n_slots']}, "
                  f"n_ctx_slot {_f['n_ctx_slot']}", flush=True)
            if LOAD_PILOT:
                # the facts are read; the lines that time requests go, and the
                # record keeps only what LOAD_PILOT_KEEP allows
                if _lp.is_file():
                    # each request's speculative counts first, from the whole log
                    _text = _lp.read_text(errors="replace")
                    counts = log_request_counts(_text, len(res.get("rows") or []),
                                                arm_concurrency(arm)) if arm_spec_type(arm) else None
                    for r, c in zip(res.get("rows") or [], counts or []):
                        r.update(c)
                    if GRAPH_DEBUG:
                        # Phase F's counts too, every arm's, before any line goes
                        g = log_graph_counts(_text, len(res.get("rows") or []), arm_concurrency(arm))
                        for r, c in zip(res.get("rows") or [], g[0] if g else []):
                            r.update(c)
                        res["log_graph_facts"] = g[1] if g else None
                    res["server_log_lines_scrubbed"] = scrub_pilot_log(_lp)
                res["load_pilot"] = LOAD_FACTS.get((arm, rep))
                res = load_pilot_record(res)
            res["server_log_sha256"] = sha256(str(_lp)) if _lp.is_file() else None
            results.append(res)
            _rec = OUT / f"{arm}__rep{rep}.json"
            # written before the crash gate runs, so a gate that hangs or fails
            # leaves the crashed arm-run, and the pid an Xid line names, on disk
            _rec.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n")
            if res.get("crashed") and CRASH_GATE:
                gate = run_crash_gate(arm, rep)
                res["crash_gate"] = gate
                _rec.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n")
                if gate["returncode"] != 0:
                    # Stopped here: later arm-runs would run in a state the
                    # phase did not register. The marker first, so a reader
                    # that sees RUN_FAILED.json can always find why.
                    (OUT / "CRASH_GATE_FAILED").write_text(f"{arm} rep{rep}\n")
                    stopped = {"problems": [f"after {arm} rep{rep} crashed, {' '.join(CRASH_GATE)} "
                                            f"failed ({gate.get('error') or 'exit ' + str(gate['returncode'])}), "
                                            f"so the run stopped"],
                               "stopped_by_crash_gate": True,
                               "observed_arm_runs": len(results),
                               "completed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
                    (OUT / "all_results.json").write_text(
                        json.dumps(results, indent=2, ensure_ascii=False) + "\n")
                    (OUT / "RUN_FAILED.json").write_text(json.dumps(stopped, indent=2) + "\n")
                    print("\n=== RUN STOPPED: the state check after a crash failed ===", flush=True)
                    sys.exit(3)

    (OUT / "all_results.json").write_text(record_json(results) + "\n")
    print(f"\n=== wrote {OUT}/ ({len(results)} arm-runs) ===")
    # RUN_COMPLETE.json is the marker every downstream consumer trusts to mean
    # "this directory holds a whole run". It used to be written unconditionally
    # once the arm loop returned, so a run in which an arm crashed - run_arm
    # records the failure and continues - still produced the marker, and the
    # integrity checker read it as an attestation of completeness. Validate
    # first; on failure write RUN_FAILED.json instead, so a partial directory
    # announces itself rather than passing silently.
    # A matrix runs for hours and the model hashes were taken once, at the
    # start. A file swapped in the middle would leave every later arm measuring
    # something else while the manifest still named the original. Hash again at
    # the end and require the same answer.
    # Every split, not only the first: the table is the second file of a Qwen4
    # quant, and a check of the first alone could not see it replaced. A split
    # that has gone is a problem in the record, not an exit before it is written.
    files_after = hash_target_files(TARGET)
    after = {"target_sha256": files_after[0].get("sha256"),
             "target_files": files_after,
             "draft_sha256": sha256(DRAFT) if DRAFT else None,
             "dflash_sha256": sha256(DFLASH) if DFLASH else None,
             "mtp_sha256": sha256(MTP) if MTP else None}
    if MODEL_SUFFIX:
        try:
            after["alt_target_files"] = files_hashed_once(target_files(ALT_MODEL), files_after)
        except (SystemExit, OSError) as e:
            after["alt_target_files"] = [{"error": str(e)}]
    if N_BUILD and not P_RUN and not Q_RUN:
        # Phase N: the second model's file, hashed at the end as at the start
        try:
            after["alt_target2_files"] = [{"path": ALT_MODEL2, "sha256": sha256(ALT_MODEL2)}]
        except (SystemExit, OSError) as e:
            after["alt_target2_files"] = [{"error": str(e)}]
    model_moved = moved_models(manifest, after)
    # Phase S's square: a super-block holds twelve of the sixteen arms, each at its condition's sub-block
    s_square = {(a, s_sub_block(a, rep)) for rep, order in enumerate(SCHEDULE) for a in order} \
        if S_RUN and ORDER_MODE == "williams" else None
    if s_square is None:
        problems = (validate_p_run if P_RUN else validate_resume_run if RESUME else validate_run)(
            OUT, arms, REPEATS, results)
    else:
        problems = validate_p_run(OUT, arms, REPEATS, results, expected=s_square)
    if model_moved:
        problems.append("a model file changed while the matrix ran: " + "; ".join(model_moved))
    stamp = {
        "model_sha256_after": after,
        "completed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "arms": arms, "repeats": REPEATS, "prompt_set": PROMPT_SET_NAME,
        "n_prompts": len(PROMPTS),
        "expected_arm_runs": len(arms) * REPEATS if s_square is None else len(s_square),
        "observed_arm_runs": len(results),
        "order_mode": ORDER_MODE,
        "schedule_is_position_balanced": manifest["schedule_is_position_balanced"],
    }
    if problems:
        stamp["problems"] = problems
        (OUT / "RUN_FAILED.json").write_text(
            json.dumps(stamp, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"\n=== RUN FAILED: {len(problems)} problem(s) ===", flush=True)
        for x in problems:
            print(f"    - {x}", flush=True)
        sys.exit(1)
    (OUT / "RUN_COMPLETE.json").write_text(
        json.dumps(stamp, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
