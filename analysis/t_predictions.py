#!/usr/bin/env python3
"""Phase T's registration: Phase S's single-request conditions on a second host.

    python3 analysis/t_predictions.py              the figures, committed as analysis/t_predictions_output.md
    python3 analysis/t_predictions.py --section    PREREGISTRATION.md's Phase T section

The arms, schedule, prompts, rules and families are Phase S's (analysis/s_predictions.py) restricted to one request
at a time. The host's values, the interference thresholds and the predictions are here; bench/t_run.py and
analysis/t_report.py read them from this file. Standard library only, but for Phase S's report, whose figures on
its own run give the predictions.
"""
from __future__ import annotations

import io
import math
import sys
from contextlib import redirect_stdout
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import s_predictions as S  # noqa: E402

CONDITIONS = S.ONE_IN_FLIGHT                                      # on, off
ARMS = tuple(S.arm(d, c) for c in CONDITIONS for d in S.KEYS)
SUPER_BLOCKS = S.SUPER_BLOCKS
SEED = S.SEED
S_RUN = "results/s1_20261229_032951"                              # Phase S's judged run
PILOT_PROMPTS = 2

# ------------------------------------------------------------------ the second host ----
KERNEL = "7.0.0-44-generic"                                       # its kernel and driver: the driver refuses others
DRIVER = "580.196.07"
POWER_LIMIT_W = 350
CUDA_TOTAL_MIB = 24115
MEMORY_CLOCK_MHZ = 9501                                           # under load; the study host's in Phase K
SERVER_CPUS = "0,2,4,6,8,10,12,14"                                # one thread of each P-core
CLIENT_CPUS = "16-18"
SAMPLER_CPU = "19"
S_SERVER_CPUS = "0-7"
ROOT_DIR = "/var/tmp/qwen4t"
HOME_DIR = f"{ROOT_DIR}/home"                                     # in place of the study host's home
KERNEL_LOG_CMD = "python3 bench/t_klog.py {since}"
CRASH_GATE = "python3 bench/t_gate.py"
BUILD_RECORD = "docs/builds/4897f0762-second-host.PROVENANCE.txt"
BUILD_RECORD_SHA = "06edc672ed97963d136408179d5bfabb097a04e2d8a08be042c9e296d4d821a0"
STOP_FILE = "/var/tmp/qwen4t-stop"

# ------------------------------------------------------------------ interference ----
OTHER_GPU_MIB = 1024                                              # card memory held by no server of the run
RESERVED_MIB = 461                                                # the second host's driver's own; not counted
OTHER_CPU_ABOVE_PILOT = 0.5                                       # cores, over any 60 s, above the pilot's median
CPU_WINDOW_S = 60
LOAD_UTIL = 50                                                    # utilisation from which a sample is under load
OTHER_UTIL = 10                                                   # another process's share of the card, per cent
OTHER_UTIL_SAMPLES = 5                                            # in any CPU_WINDOW_S; more is interference
MEMORY_CLOCK_SHARE = 0.01                                         # of the samples under load, at another clock
CLOCK_STOP_SHARE = 0.5                                            # from which the driver stops at once
PILOT_CPU_MAX = 0.5                                               # cores: the pilot's median of the others' time
TEARDOWN_HEADROOM_MIB = 512                                       # a stopped server's memory; the study host's 128
GAP_S = 30                                                        # the card's sampler silent for longer
IDLE_GPU_MIB = 234                                                # the desktop's share, measured idle
MEMORY_MAX_GIB = 26                                               # the unit's cap, with no swap
ORDERING = ("Phase T's sub-blocks: one repeat is a super-block, one Williams-square row of one condition's four "
            "arms; balanced within each condition's sub-blocks, not within a repeat")

# ------------------------------------------------------------------ predictions ----
NEAR = 0.05                                                       # Phase S's estimate, plus or minus


@lru_cache(maxsize=None)
def s_figures() -> dict:
    """Phase S's report on its judged run: the single-request E, L and U estimates, the decisions and the known
    negative."""
    import s_report as SR
    a = SR.analyse(ROOT / S_RUN)
    j = a["judgement"]
    out = {"e": {}, "l": {}, "u": {}, "within": {}, "depth": {}, "borne": {},
           "kn": (j["kn"]["holds"], j["kn"]["differ"], j["kn"]["pairs"])}
    for c in j["comparisons"]:
        if c["cond"] not in CONDITIONS or not c["judged"]:
            continue
        r = math.exp(c["m"])
        if c["family"] == "E":
            out["e"][c["cond"], c["depths"][0]] = r
        else:
            out["l" if c["family"] == "L" else "u"][c["cond"]] = r
            if c["family"] == "U":
                out["within"][c["cond"]] = bool(c["within"])
    for cond in CONDITIONS:
        out["depth"][cond] = j["conditions"][cond]["depth"]
        out["borne"][cond] = bool(j["conditions"][cond].get("borne_out"))
    return out


def e_range(ratio: float) -> tuple[str, str]:
    """Phase S's estimate plus or minus NEAR, rounded half up to two decimals."""
    def r(x: float) -> str:
        return f"{math.floor(x * 100 + 0.5) / 100:.2f}"
    return r(ratio * (1 - NEAR)), r(ratio * (1 + NEAR))


def schedule() -> list[dict]:
    """Phase S's sub-blocks of the single-request conditions, in Phase S's order."""
    return [x for x in S.schedule() if x["cond"] in CONDITIONS]


def predictions() -> list[str]:
    f = s_figures()
    words = {"on": "with thinking on", "off": "with thinking off"}
    spans = {c: [" to ".join(e_range(f["e"][c, d])) for d in S.DEPTHS] for c in CONDITIONS}
    ranges = ", and ".join(f"{', '.join(spans[c][:-1])} and {spans[c][-1]} {words[c]}" for c in CONDITIONS)
    return [
        "The known negative holds over the eight arms that it can judge.",
        "The rule gives depth 2 and bears it out, thinking on and thinking off, and family L shows depth 1 more than "
        "2 % slower than depth 2 at both.",
        f"Depths 1, 2 and 3 over no speculation round to within {ranges}.",
        "For each of the eight arms and each of the 100 prompts, the response's text is the one Phase S's judged run "
        "recorded for that arm and prompt, and its drafted and accepted counts are that run's.",
    ]


def outcomes() -> list[tuple[str, str, str]]:
    """(key, how a condition can come out, the sentence the README then gets)."""
    lead = "On a second host (bare metal, its RTX 3090 at 350 W), the same rule on the same prompts"
    return [
        ("within", "borne out, and depth 2 shown not more than 2 % slower than depth 3",
         f"{lead} also gave depth 2 with thinking {{on|off}}, and depth 2 was shown not more than 2 % slower than depth 3."),
        ("not shown", "borne out, and that not shown",
         f"{lead} also gave depth 2 with thinking {{on|off}}; whether depth 2 is within 2 % of depth 3 was not shown "
         "there."),
        ("not borne", "depth 2, not borne out",
         f"{lead} gave depth 2 with thinking {{on|off}} without bearing it out; the README's setting stays."),
        ("other", "another depth, or no speculation",
         f"{lead} gave {{depth N|no speculation}} with thinking {{on|off}}; the README's setting stays."),
        ("none", "no decision", "A second host reached no decision with thinking {on|off}."),
        ("gated", "no verdicts after the one rerun", "A run on a second host gave no verdicts: {the reason}."),
        ("never", "the phase never runs", "Nothing; a dated note in this section says why."),
    ]


def section() -> str:
    """PREREGISTRATION.md's Phase T section, its figures from this module."""
    f = s_figures()
    arm_lines = "\n".join(f"{i}. `{a}`" for i, a in enumerate(ARMS, 1))
    u_off = f["u"]["off"]
    p = []
    p.append("## Phase T: Phase S's single-request conditions on a second host")
    p.append(
        "Registered before any Phase T load pilot or run. On the second host, before this was committed, llama.cpp "
        "had been built, `llama-server --list-devices` had run, the model file had been copied there and checked "
        "against its sha256, and the driver had been rehearsed with Phase H's prompts, one server killed on purpose; "
        "no prompt of Phase S's file had been sent to a server there, and no rate measured there had been read. "
        "`python3 analysis/t_predictions.py --section` prints this section whole. Any later revision is listed at "
        "the end of this section with what had run by then.")
    p.append(
        f"**Why.** Every run of this study ran on one host, a KVM guest. Phase S, on 100 prompts no earlier run had "
        f"used, gave depth {f['depth']['on']} with thinking on and depth {f['depth']['off']} with thinking off, one "
        "request at a time, and bore it out at both. Whether the same rule on the same prompts gives the same "
        "decision on another machine has not been tested.")
    p.append(
        "**The second host.** Bare metal, with no hypervisor: an Intel i9-13900K (8 P-cores of two threads each and "
        f"16 E-cores), 31 GiB of memory, Ubuntu 24.04.5, kernel {KERNEL}, NVIDIA driver {DRIVER}, and one "
        f"RTX 3090 with {CUDA_TOTAL_MIB:,} MiB of CUDA memory whose default and maximum power limit are "
        f"{POWER_LIMIT_W} W. Its boot service sets the {POWER_LIMIT_W} W limit and locks the memory clock at "
        "9,751 MHz and the graphics clock at 2,100 MHz. Its clock offsets are 0. Other people use it, and it has a "
        f"desktop session that held {IDLE_GPU_MIB} MiB of the card's memory when idle.")
    p.append(
        "**Questions.** With thinking on and with thinking off, one request at a time, at temperature 0, on Phase S's "
        "prompts: Phase S's E (is each of depths 1, 2 and 3 faster than no speculation, and by more than 1 %), L (is "
        "depth 1 more than 2 % slower than depth 2) and U (is depth 2 more than 2 % slower than depth 3).")
    p.append(
        f"**Phase S's, unchanged.** The prompts (`bench/prompts/s_prompts.jsonl`, sha256 `{S.PROMPTS_SHA}`), the "
        "model file and its two splits, llama.cpp's commit and each server's flags, the requests, the eight arms of "
        "the single-request conditions, the known negative, the collapse rule, rates and estimates, the families at "
        "the interval levels Phase S set (computed for four conditions and not recomputed for two), the decision rule "
        "and what bears the README's depth out, the crash rule and the retry rounds, and the error rates at a "
        "condition.")
    p.append("**Arms.** Eight, in one invocation of the driver:\n\n" + arm_lines)
    p.append(
        "**Schedule.** Phase S's, with the sub-blocks of two and of four requests in flight left out and the others "
        "in Phase S's order: eight super-blocks of one sub-block each, thinking on in the even ones and thinking off "
        "in the odd. Each condition keeps its 4 x 4 Williams square.")
    p.append(
        "**The build.** llama.cpp at Phase N's commit, built on the second host with gcc 13.3.0 (this study's host "
        "used 14.2.0) and CUDA 13.3.1's nvcc 13.3.73, cudart 13.3.29 and cuBLAS 13.6.0.2, configured as Phase N's "
        "build was with `-DGGML_CCACHE=OFF` and `-DCUDAToolkit_ROOT` added, and without TLS, the OpenSSL headers not "
        "being installed there. Its record is "
        f"`{BUILD_RECORD}` (sha256 `{BUILD_RECORD_SHA}`). The cuBLAS, cuBLASLt and cudart files a server there maps "
        "are byte for byte those of Phase S's servers, and each of the 7,091 GPU kernels in its libggml-cuda has the "
        "same instructions as in Phase N's build; their symbol names differ in hashes of source paths. The web UI "
        "built into llama-server differs, and every server runs with `--no-webui`.")
    p.append(
        "**What differs from Phase S.**\n\n"
        "| | Phase S | Phase T |\n"
        "|---|---|---|\n"
        f"| NVIDIA driver | 610.43.02 | {DRIVER} |\n"
        f"| power limit | 420 W | {POWER_LIMIT_W} W, the card's maximum |\n"
        "| clock offsets | set to 0 for the run and restored | 0 as booted, never set, read at the start and end |\n"
        "| clock locks | none | the boot service's two locks removed before the run and restored after it; "
        f"under load the memory clock is {MEMORY_CLOCK_MHZ:,} MHz, which this study's host held at stock clocks in "
        "Phase K |\n"
        f"| CPUs | server {S_SERVER_CPUS}, client 8-10, samplers 11 | server {SERVER_CPUS.replace(',', ', ')} (one "
        f"thread of each P-core), client {CLIENT_CPUS}, sampler {SAMPLER_CPU} |\n"
        f"| memory | not capped | the run capped at {MEMORY_MAX_GIB} GiB, with no swap |\n"
        "| privilege | the driver used sudo | the driver uses none |\n"
        "| kernel log | `sudo journalctl -k` | `journalctl -k`, its NVRM lines alone |\n"
        "| VRAM temperature | tried through sudo, none read | not tried, which needs root |\n"
        f"| a stopped server's memory | back within 128 MiB of its start | within {TEARDOWN_HEADROOM_MIB} MiB, the "
        "card also driving a desktop |\n"
        "| unit tests | run on the host before the run | run on this study's host at the run's commit, their "
        "output committed with the run; the second host runs the host's checks |\n"
        "| records | as the driver writes them | no hostname, account name or other user's process; the card's UUID "
        "replaced before the commit |")
    p.append(
        "**Interference.** Each second the card's state, its compute processes, each process's use of the card, "
        "the run's swap and the processors' busy time are sampled, and every 30 s the boot service's start and "
        "`dpkg.log` are read. The "
        "driver stops the run at the first sample that shows any of these, and the report computes no verdict and "
        "scores no prediction from a run whose records show one:\n\n"
        "- a compute process on the card that is not one of the run's;\n"
        f"- more than {OTHER_UTIL_SAMPLES} samples in any {CPU_WINDOW_S} s, among those with utilisation of "
        f"{LOAD_UTIL} % or more and a server of the run on the card, in which a process not of the run, a "
        f"desktop program among them, used {OTHER_UTIL} % or more of the card's shader, encoder or decoder time, "
        "by NVML's per-process reading;\n"
        f"- more than {OTHER_GPU_MIB:,} MiB of the card's memory held by none of the run's servers, the driver's own "
        f"reservation ({RESERVED_MIB} MiB there) not counted, or a server's share of it unreadable;\n"
        f"- processor time outside the run's processes, averaged over any {CPU_WINDOW_S} s, more than "
        f"{OTHER_CPU_ABOVE_PILOT} core above the load pilot's median over such windows;\n"
        "- a process of the run with memory in swap;\n"
        f"- a memory clock other than {MEMORY_CLOCK_MHZ:,} MHz in more than {MEMORY_CLOCK_SHARE * 100:.0f} % of the "
        f"samples with utilisation of {LOAD_UTIL} % or more and a server of the run on the card, counted over the "
        f"whole run (the driver stops sooner when more than {CLOCK_STOP_SHARE * 100:.0f} % of 300 or more such "
        "samples are);\n"
        f"- a power limit other than {POWER_LIMIT_W} W;\n"
        f"- the card's sampler silent for more than {GAP_S} s, or the boot service or `dpkg.log` unreadable;\n"
        "- the boot service started again, an NVIDIA or CUDA package installed, upgraded or removed, or a reboot;\n"
        f"- a file at `{STOP_FILE}`, which anyone on the host may make to ask the run to stop.\n\n"
        f"The rule on others' use leaves samples below {LOAD_UTIL} % out because, in a rehearsal of this harness, while a "
        "server read its model in, NVML's reading gave the desktop's shell up to 18 % of the card at a utilisation "
        "below 20 %.")
    p.append(
        "**The operator.** From the driver's start to `RUN_COMPLETE`, or, for a run that ends without it, to the "
        "driver's exit, the operator's machine opens no SSH connection to the second host. Before the report first "
        "prints a run's report, the operator's session logs are read for this, and what they show is written to "
        "`ACTIVITY.txt` with one line `SSH connections to the second host from the driver's start to its end: N`; "
        "unless N is 0 it is a breach, written to `STOPPED.txt` too, and the report computes no verdict and scores "
        "no prediction.")
    p.append(
        "**No verdicts, stopped runs and reruns.** Phase S's, with `analysis/t_report.py`, this phase's arms, files "
        "and load pilot, the interference rules above, and the operator rule above in place of the activity rule's "
        "tool calls on the host. The offsets are not zeroed for the run, and the report asks for them read as 0 at "
        "its start and end. A run stopped by an interference rule, the stop file among them, or by the unit's "
        "10-hour cap is stopped by something other than the operator. There is one rerun in all, after a dated "
        "note. As there, a completed run whose known negative fails or cannot be judged is not run again unless "
        "the operator rule was broken or its build, files, prompts, design or manifest settings were not the "
        "registered ones; an interference the report finds in it does not change that. The report also asks the "
        f"run's samples for one in which NVML's per-process reading gives a server of the run {LOAD_UTIL} % or "
        "more, so that the reading that watches others is known to work.")
    p.append(
        "**The driver** runs under an ordinary account with `NoNewPrivileges`, so nothing it starts can gain "
        "privilege, inside a temporary systemd unit. The unit removes the clock locks and stops the daily package "
        "timers before the driver starts, and restores both after it stops. The driver refuses another kernel or "
        "NVIDIA driver than the ones above, and starts nothing while apt's daily services are running. As Phase S's, "
        "it writes a pilot's or a run's directory only once every check before the first server has passed; a "
        "refusal before that is neither, and the unit's log keeps it.")
    p.append(
        "**Load pilot.** Before the run, `python3 bench/t_run.py --pilot` on the second host: each of the eight arms "
        f"once with the run's argv and request bodies, warmed up and sent the first {PILOT_PROMPTS} prompts of Phase "
        "H's file. Its control is Phase S's for these arms with this card's memory total: each depth-n arm's logged "
        "`n_max` is n, and each MTP arm accepts at least its floor over those prompts, 0.341 at depth 1, 0.256 at "
        "depth 2 and 0.191 at depth 3. It also requires the card at offsets 0 and 350 W at its start and end, no "
        f"interference, a sample in which NVML's per-process reading gives a server of the run {LOAD_UTIL} % or "
        "more, and 60 s windows from which the median of other processes' cores is taken, a median of at most "
        f"{PILOT_CPU_MAX} core. Phase S's rules on "
        "a failed pilot, a crash and a hang apply. The run starts only from a passing pilot at its commit, or at an "
        "ancestor of it that differs in this file alone.")
    p.append(
        "**Predictions.** Guesses from Phase S's figures and the facts above; no verdict depends on them. The "
        "processor, the virtual machine, the driver, the kernel, the power limit and the card all differ at once, "
        "so no difference between the two hosts' figures will be put down to any one of them. In Phase K, at 420 W, "
        "the card drew 382.9 W in depth 3's decode windows and 369.4 W in depth 2's, and at a 350 W limit depth 3's "
        "rate was estimated 0.9 % lower and depth 2's 0.5 % lower, the second not told apart from no difference; "
        "with thinking off Phase S read depth 2 over depth 3 at "
        f"{u_off:.4f}.\n\n" + "\n".join(f"{i}. {x}" for i, x in enumerate(predictions(), 1)))
    p.append(
        "**Scoring.** As Phase S's, each range and direction on its own, and no prediction is scored from a stopped "
        "run, or from one whose records show interference or a connection. The fourth holds only if all 800 arm-and-prompt pairs "
        "agree: it is wrong when any pair differs, and not scored when none differs but one lacks a counted "
        "response; the report gives how many differ.")
    p.append(
        "**What the README says.** At each condition, one of these; the README's setting stays in every case, and "
        "the sentence speaks for these 100 prompts and this host alone.\n\n"
        "| outcome | sentence |\n|---|---|\n"
        + "\n".join(f"| {a} | {b.replace('|', chr(92) + '|')} |" for _, a, b in outcomes()))
    return "\n\n".join(p) + "\n"


def figures_text() -> str:
    f = s_figures()
    out = io.StringIO()
    with redirect_stdout(out):
        print("# Phase T: the figures its registration rests on\n")
        print(f"From Phase S's report on `{S_RUN}`, one request at a time.\n")
        print("| condition | depth 1 | depth 2 | depth 3 | L: depth 1 over 2 | U: depth 2 over 3 | decision |")
        print("|---|---|---|---|---|---|---|")
        for c in CONDITIONS:
            print(f"| {c} | " + " | ".join(f"{f['e'][c, d]:.4f}" for d in S.DEPTHS)
                  + f" | {f['l'][c]:.4f} | {f['u'][c]:.4f}{' (within 2 %)' if f['within'][c] else ''} | depth "
                  f"{f['depth'][c]}{', borne out' if f['borne'][c] else ''} |")
        holds, differ, pairs = f["kn"]
        print(f"\nThe known negative {'holds' if holds else 'does not hold'}: {differ} of {pairs} pairs differ.\n")
        print("Prediction 3's ranges, each estimate plus or minus 5 %:\n")
        for c in CONDITIONS:
            print(f"- {c}: " + ", ".join(f"depth {d} {e_range(f['e'][c, d])[0]} to {e_range(f['e'][c, d])[1]}"
                                         for d in S.DEPTHS))
        print("\nThe schedule, Phase S's sub-blocks of these conditions in its order:\n")
        for x in schedule():
            print(f"- super-block {x['super']}, {x['cond']}, sub-block {x['sub']}: {', '.join(x['arms'])}")
    return out.getvalue()


def main(argv: list[str]) -> int:
    if argv == ["--section"]:
        sys.stdout.write(section())
    elif not argv:
        sys.stdout.write(figures_text())
    else:
        print(__doc__)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
