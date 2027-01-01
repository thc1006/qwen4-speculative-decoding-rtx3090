# The crashes

In Phases A, A2, D and E, 18 to 26 % of runs (one setting over the 40 prompts
in one block) ended with an Xid 109 in the kernel log (a context-switch
timeout) while a prompt was being processed; in Phase F, 36 %
([counts](../analysis/crash_summary_20261207.md)). Restarting llama-server always
recovered. In Phases A and A2 every Xid 109 was treated as a host fault. In
Phases D to F, a speculative setting that crashed in two or more blocks of a
session counted as crashing and was not judged, and its Xid 109s were excused
only if a run without speculation in the same session (in D3, at the same
number of requests in flight) also had one. Phase G replaced this rule; from G
on, a hang during prompt processing counts against no setting. Phase B, with
llama-bench, had three failures: one Xid 109 and two faults of another kind
(Xid 13 with 31 or 43).

A replay then sent prompts alone, asking for one token each, to a server
without speculation. It reproduced the Xid 109 within minutes, as a GPU hang;
the other two faults did not appear ([findings](xid_findings.md)).
llama-server processes a prompt in batches. At the default `-ub` of 512, each
prompt here of n tokens, up to 516, goes in as 24 tokens, then the main chunk
of n − 28, then the last 4.

- At the default `-ub`, 43 of 967 prompt requests crashed, all at prompts
  whose main chunk was 150 to 340 tokens; none of the 229 whose main chunk
  was 350 to 420 did, nor any of the 76 at 120 to 140.
- With `-ub 128`, 3 of 6,129 crashed, all at one 428-token prompt.
- With `CUDA_LAUNCH_BLOCKING=1`, 7 of 4,689 MT-Bench prompt requests
  crashed, all caught at the error check after llama.cpp's quantised
  matrix-multiply kernel (`launch_mul_mat_q`). This does not separate a
  defect in that kernel from a card driven past its margin.

The host applies clock offsets at boot (+100 MHz graphics, +800 MT/s memory).
A later replay alternated the clock offsets as booted with both at 0, which
restores the card's stock maximum clocks (2,130 MHz graphics, 9,751 MHz
memory). With the offsets, 44 of 821 prompt requests crashed; at 0, none of
9,147, although the card then ran hotter: its median busy temperatures, 79 and
80 °C, were above 66 °C, the highest it reached with the offsets in that
replay. Which of the two offsets matters is not known. Phases A to F ran with the offsets and at
the default `-ub`. Phase G ran at stock clocks and the default `-ub`, and none
of its 576 requests crashed, with prompts of up to 113,659 tokens. It ran no
arm with the offsets, and only one prompt, b4 at 113,664 (18 requests), was
processed in part as 150 to 340 tokens at once, the range in which all but one
of the replayed crashes at the default `-ub` came; its lack of crashes does not show that the offsets
caused them ([findings](xid_findings.md#the-clock-offsets-2026-12-08)).

Phase H, also at stock clocks and the default `-ub`, had no crash in 3,600
requests on short prompts, 612 of them on the 17 prompts processed in part as
150 to 340 tokens at once; it ran no arm with the offsets either. Phase M, on
the same prompts, at stock clocks and the default `-ub`, had no crash in
10,000 requests, 1,700 of them on those 17 prompts, and ran no arm with the
offsets. Phase I, on the same prompts with responses of up to 2,048 tokens, at
stock clocks and the default `-ub`, had no crash in 3,600 requests, 612 of
them on those 17 prompts, and ran no arm with the offsets. Phase J, on Phase
G's documents at 65,536 and 113,664 tokens, at stock clocks and the default
`-ub`, had no crash in 576 requests, 36 of them on b4 at 113,664, the one
prompt processed in part as 150 to 340 tokens at once, and ran no arm with the
offsets. Phase K, on Phase H's prompts at power limits of 420 to 220 W, at
stock clocks and the default `-ub`, had no crash in 8,000 requests, 1,360 of
them on Phase H's 17 prompts with such a piece, and ran no arm with the
offsets. Phases N, P, Q and R, on Phase H's prompts on upstream 4897f0762, at
stock clocks and the default `-ub`, had no crash in 3,600, 6,400, 6,400 and
9,600 requests and ran no arm with the offsets. Of these, 1,600 of Phase P's
ran MTP at depth 2 with two or four requests in flight, and 4,800 of Phase R's
ran MTP at depth 1 or 2 with two or four. Phase S, on 100 other prompts on the
same build and settings, had no crash in 9,600 requests in either of its two
runs, 4,800 of each with MTP at depth 1, 2 or 3 in two or four requests in
flight, and ran no arm with the offsets. Phase T, on Phase S's prompts on a
second host, with both offsets 0 and the default `-ub`, had no crash in 3,200
requests and ran no arm with the offsets. Phase V, on 100 more prompts on the
same build, with both offsets 0 and the default `-ub`, had no crash in 14,400
requests, 9,600 of them with MTP at depth 1, 2 or 3 in two or four requests in
flight, and ran no arm with the offsets. On upstream 4897f0762, which prompts
were processed in part as 150 to 340 tokens at once was not counted.
