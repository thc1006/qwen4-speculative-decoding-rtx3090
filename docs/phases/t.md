# T: Phase S's single-request conditions on a second host

Every earlier phase ran on one host, a KVM guest. Phase T ran Phase S's eight
arms with one request in flight (no speculation and draft depths 1, 2 and 3,
each with thinking on and off) on a second host: bare metal, an i9-13900K,
Ubuntu 24.04, NVIDIA driver 580.196.07, and an RTX 3090 at its 350 W limit
with stock clock offsets. Other people use that host, and it has a desktop
session. The prompts, model file, llama.cpp commit, server flags and requests
were Phase S's; the build was made there with gcc 13.3.0 and CUDA 13.3.1.

| comparison | thinking on | Phase S | thinking off | Phase S |
|---|---|---|---|---|
| depth 1 over no speculation | 1.3334 (1.3117 to 1.3555) | 1.3324 | 1.3574 (1.3329 to 1.3823) | 1.3563 |
| depth 2 over no speculation | 1.4598 (1.4115 to 1.5097) | 1.4690 | 1.5057 (1.4517 to 1.5617) | 1.5136 |
| depth 3 over no speculation | 1.4383 (1.3695 to 1.5106) | 1.4583 | 1.5208 (1.4423 to 1.6036) | 1.5403 |
| depth 1 over depth 2 | 0.9135 (0.9001 to 0.9270) | 0.9070 | 0.9015 (0.8870 to 0.9162) | 0.8961 |
| depth 2 over depth 3 | 1.0149 (0.9989 to 1.0312) | 1.0074 | 0.9901 (0.9731 to 1.0074) | 0.9826 |

Intervals are 99.58 % against no speculation and 97.50 % between depths, over
prompts, 99 with thinking on and 95 with it off: prompts with a response under
32 tokens are left out, as registered. The "Phase S" columns are its estimates
on the first host.

The rule gives depth 2 with thinking on and off and bears it out at both.
Depth 1 was shown more than 2 % slower than depth 2. With thinking on, depth 2
was also shown to lose no more than 2 % to depth 3 (0.9989 to 1.0312); with
thinking off that was not shown (0.9731 to 1.0074). The first host gave the
same verdicts.

All 800 pairs of arm and prompt got the response text and the drafted and
accepted token counts that Phase S's judged run recorded, so the two hosts'
rates are over the same responses. Tokens a second, arm by arm, were 0.979 to
0.995 of Phase S's (125.7 against 126.6 without speculation with thinking on,
183.7 against 186.2 at depth 2). The hosts differ in processor,
virtualisation, operating system, driver, kernel, compiler and card, and the
runs in power limit, CPU pinning and memory cap; no part of the difference is
put down to any one of these.

All 3,200 requests counted and none crashed. A first load pilot was refused
because less than 24 GiB of memory was available. The operator then closed 113
crash dialogs and deleted 93 crash reports that a job of the operator's for
another project had left on the host; the next pilot passed, and the run
started from it.

The driver sampled the host every second. NVML's per-process reading gave a
process not of the run 10 % or more of the card's shader, encoder or decoder
time in 233 of 13,415 samples, 38 of them while a server of the run had 10 %
or more too. The run stayed within the interference rules, which allow both at
once in at most 5 samples of any 60 s. No compute process but the run's was on
the card. Before the start, a snap refresh that fell due during the run was
held for 11 hours, which needed root. The operator's machine opened no SSH
connection to the host while the run ran; the connection that started the run
closed 45 seconds after the start.

No setting changes. These figures are for temperature 0, these 100 prompts and
this host.

[Verdicts and caveats](../../PREREGISTRATION.md#phase-t-results-2027-01-01),
[report](../../analysis/t_report_t1_20261231_141350.md), [raw
data](../../results/t1_20261231_141350), [load
pilot](../../results/pilot/tload_20261230_214912).
