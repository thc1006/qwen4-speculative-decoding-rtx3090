# The Xid 109 hang: what the replay found, 2026-12-07

Diagnostic, not a registered phase. The tool and how to read it are in
`docs/xid_replay.md`; the reports are
`analysis/diag/replay_report_step1_20261207.md` and
`analysis/diag/replay_report_blocking_20261207.md`, from the runs in
`results/diag/`. The runs of 2026-12-07 used main at c077d7f, the
`baseline` server of Phases A to F (no speculation), the clock offsets as in
every phase, and no locked clock; the session of 2026-12-08 has its own
section below.

## What was run

Prefill-only requests (one generated token, no prompt cache), each prompt
processed whole, over six MT-Bench prompts behind most earlier crashes, mt133
as a control, and synthetic prompts whose main chunk at the default `-ub` runs
from 120 to 420 tokens. A server that died was restarted and the run went on.

1. 22:31 to 23:20: the default `-ub` (512) and `-ub 128`, alternated in four
   10-minute slices, A B A B.
2. 23:21 to 23:37: the default `-ub` with `CUDA_LAUNCH_BLOCKING=1`, the
   MT-Bench prompts only, 15 minutes.

## What it found

- **The hang reproduces within minutes.** At the default `-ub`, 43 of 967
  prefills failed (22 of 513 and 21 of 454 in the two slices). Every failure
  was a crash with an Xid 109, Info 0xc003, against its own server (46 of 46
  in step 1); a restart recovered each time.
- **It follows the size of the batch.** At the default `-ub`, failures came at
  main chunks from 150 to 340 tokens and none at 350 to 420 (0 of 229) or 120
  to 140 (0 of 76). Prompts whose main chunk lies in 165 to 220, the range of
  the six MT-Bench prompts behind most earlier crashes, failed in 25 of 305;
  those six themselves in 13 of 154, and mt133, whose main chunk is 364, in
  none of 26.
- **`-ub 128` nearly removes it.** With `-ub 128`, 3 of 6129 prefills failed,
  all three at one synthetic prompt of 428 tokens; prompts whose main chunk at
  the default `-ub` lies in 165 to 220 failed in none of 1933.
- **The failing kernel is MMQ.** With `CUDA_LAUNCH_BLOCKING=1`, all seven
  failures were reported at `launch_mul_mat_q`
  (`ggml/src/ggml-cuda/template-instances/../mmq.cuh:1600`), the error check
  after the quantized matrix product's main kernel, on the path that splits
  the work across blocks (stream-k) and needs a fixup pass.
- **Serializing the launches made it rarer in one run.** With
  `CUDA_LAUNCH_BLOCKING=1` the MT-Bench prompts failed in 7 of 4689 prefills;
  in the step-1 slices without it, in 13 of 180. That run was not alternated
  with a control, held only the MT-Bench prompts, and ran with fewer
  crash-and-restart pauses, so the card was hotter for most of it than in any
  default-`-ub` slice. The `-ub 128` slices also ran hotter than the default
  ones; the report does not break the counts down by temperature.
- **The card hangs rather than faults.** From about 2 s after the request's
  start, utilisation stays at 99 % or more while power falls to about 150 W,
  until the driver's context-switch timeout ends the context and the server
  aborts, 5 to 12 s after the start. The graphics clock just before a request
  showed no clear relation to failing.

## What it does not show

Whether the clock offsets are needed for the hang. A locked clock (`nvidia-smi
-lgc`) would move the card to a lower bin but keep the +100 MHz graphics
offset at every bin, and leaves the +800 memory offset alone, so it cannot
answer this; only a run with the offsets removed can, and the session of
2026-12-08 below was such a run. Nothing in these two runs separates a defect
in the MMQ kernel from a card that a defect-free kernel drives past its margin
at these sizes. The size dependence fits either. The server runs its kernels
on one stream here, so `CUDA_LAUNCH_BLOCKING` does not change their order or
let them overlap; it adds a pause after each launch, which changes the load as
much as any timing.

## What follows for the benchmark

Phases A and D to F ran at the default `-ub`, and their crashes have this
hang's signature: an Xid 109 against the server at the start of a prefill, at
the same prompts. Phase B's one Xid 109 was at `launch_mul_mat_q`
(`mmq.cuh:1600`) as here; its other two failures were faults of another kind
(Xid 13 with 31 or 43), which no replay run produced. A later phase can pass
`-ub 128` to all arms to make the hang rare; that changes how prompts are
processed (smaller batches) and has to be registered and its prompt-processing
cost measured before a phase relies on it. After the session below, Phase G
and later phases run at stock clocks instead.

## The clock offsets, 2026-12-08

Diagnostic, not a registered phase. Main at 8b67be5, `bench/run_replay.sh`
with and without `--zero-offsets` (`docs/xid_replay.md`), the `baseline`
server, the default `-ub`, synthetic prompts whose main chunk runs from 150 to
340 tokens and the seven MT-Bench prompts. Four 10-minute slices from 01:07 to
02:01, the offsets as booted (+100 MHz graphics, +800 MT/s memory) and both at
0 alternated, A B A B. Report:
`analysis/diag/replay_report_offsets_20261208.md`; the pooled counts and the
card's temperature, power and clock:
`analysis/diag/offsets_summary_20261208.md` (`analysis/offsets_summary.py`);
runs: `results/diag/xid_replay_20261208_*_off*`.

- **With both offsets at 0 nothing failed.** As booted, 44 of 821 prefills
  failed (22 of 381 and 22 of 440); with the offsets at 0, none of 9,147
  (4,540 and 4,607; exact 95 % upper bound 0.0004). Prompts whose main chunk
  lies in 165 to 220 failed in 28 of 366 as booted and in none of 4,065 at 0.
  Every failure was a crash with an Xid 109, Info 0xc003, naming its own
  server, and the server was restarted after each and came up healthy. The
  zeroed slices answered eleven times as many requests because they had no
  hangs and restarts to wait out.
- **The zeroed slices ran hotter.** In the samples where the card was busy,
  the zeroed slices had medians of 79 and 80 °C (at most 82) and of 350 and
  353 W. As booted, most busy samples fell in hangs (191 of 235 and 187 of
  239), and the busy medians were 151 and 152 W; outside the hangs the
  medians were 61.5 and 63 °C (at most 66) and 308 and 339 W. A cooler card
  does not explain the difference.
- **Zeroed, the card had its stock maximum clocks.** nvidia-smi reported
  maximum clocks of 2,130 and 9,751 MHz with the offsets at 0, the stock
  values in PREREGISTRATION.md's erratum. While busy, the zeroed card's
  graphics clock had a median of 1,905 MHz and reached at most 1,965 and
  1,980; as booted, outside the hangs, the medians were 2,017.5 and 2,040.
- **H1 of `docs/xid_replay.md`, an overclocked operating point that is not
  stable enough, predicted a drop with the offsets at 0; H2 and H3 predicted
  no change.** The drop came. It does not show that the MMQ kernel is free of
  a defect that stock clocks merely avoid.

What it does not show: which offset matters, since both were set to 0
together. As booted, the busy clock outside the hangs was above the 1,980 MHz
the zeroed card reached at most in 80 of 96 samples, and 1 s samples do not
show the clock at the moment a hang began; a higher clock, or the lower
voltage at which a positive offset reaches a given clock, would fit the
graphics offset, and the data fit the memory offset equally. It covers prefill
of short prompts on the `baseline` server, one card, twenty minutes for each
condition; none in 9,147 bounds the rate at stock clocks, it does not show the
hang cannot happen there. Phases A to F all ran with the offsets, and their
crash shares are those of the overclocked card.

What follows: the owner decided on 2026-12-08 that Phase G and later phases
run with both offsets at 0 for the whole run, restored afterwards, and at the
default `-ub`, which drops the `-ub 128` plan. Phase G's registration is
revised before it runs.

Phase G then ran at stock clocks on 2026-12-08. Its three load pilots that
reached the card (63 requests) and its run (576 requests, with MTP and
without, on prompts of up to 113,659 tokens) had no crash, and their kernel
logs no Xid line (PREREGISTRATION.md, "Phase G results, 2026-12-08"). That
does not show that the offsets caused the earlier crashes: no arm of Phase G
ran with the offsets, and only two of its prompts held a partial piece of 150
to 340 tokens, b4 at 113,664 in the run (18 requests, 248 tokens) and b1 at
121,856 in the load pilot at `-c 122880` (3 requests, 290 tokens).

Phase H, at stock clocks and the default `-ub`, on Phase A's server with 100
short prompts, had no crash in its load pilot (12 requests) or its run (3,600
requests), and the kernel logs of both hold no Xid line (PREREGISTRATION.md,
"Phase H results, 2026-12-09"). 17 of its prompts are processed in a piece of
150 to 340 tokens; their 612 requests in the run were all answered. As with
Phase G, this does not show that the offsets caused the earlier crashes: no
arm of Phase H ran with the offsets.

Phase M, at stock clocks and the default `-ub`, on Phase H's server and
prompts, had no crash in its load pilot (20 requests) or its run (10,000
requests), and the kernel logs of both hold no Xid line (PREREGISTRATION.md,
"Phase M results, 2026-12-11"). The 17 prompts processed in a piece of 150 to
340 tokens had 1,700 requests in the run, all answered. As with Phases G and
H, this does not show that the offsets caused the earlier crashes: no arm of
Phase M ran with the offsets.

Phase I, at stock clocks and the default `-ub`, on Phase H's server and
prompts with responses of up to 2,048 tokens, had no crash in its load pilot
(12 requests) or its run (3,600 requests), and the kernel logs of both hold no
Xid line (PREREGISTRATION.md, "Phase I results, 2026-12-12"). The 17 prompts
processed in a piece of 150 to 340 tokens had 612 requests in the run, all
answered. As with Phases G, H and M, this does not show that the offsets
caused the earlier crashes: no arm of Phase I ran with the offsets.

Phase J, at stock clocks and the default `-ub`, on Phase G's server on the
#33778 build and its documents at 65,536 and 113,664 tokens, had no crash in
its load pilot (24 requests) or its run (576 requests), and the kernel logs of
both hold no Xid line (PREREGISTRATION.md, "Phase J results, 2026-12-13"). Its
one prompt with a partial piece of 150 to 340 tokens, b4 at 113,664 (248
tokens), had 36 requests in the run, all answered. As with Phases G, H, M and
I, this does not show that the offsets caused the earlier crashes: no arm of
Phase J ran with the offsets.

Phase K, at stock clocks and the default `-ub`, on the #33778 build with the
new file and Phase H's prompts, at power limits of 420, 350, 280, 250 and
220 W, had no crash in its load pilot (40 requests) or its run (8,000
requests, and those sent while the card settled after each change of the
limit), and the kernel logs of both hold no Xid line (PREREGISTRATION.md,
"Phase K results, 2026-12-15"). The 17 prompts processed in a piece of 150 to
340 tokens had 1,360 requests in the run, all answered. As with Phases G, H,
M, I and J, this does not show that the offsets caused the earlier crashes: no
arm of Phase K ran with the offsets.

Phases N and P, at stock clocks and the default `-ub`, on upstream 4897f0762
with Phase H's prompts, had no crash in their runs (3,600 and 6,400 requests),
Phase P's 1,600 of them with MTP at depth 2 and two or four requests in
flight, and the kernel logs of both runs hold no Xid line (PREREGISTRATION.md,
"Phase N results, 2026-12-16" and "Phase P results, 2026-12-18"). As with the
phases before them, this does not show that the offsets caused the earlier
crashes: neither ran an arm with the offsets.

Phase Q, at stock clocks and the default `-ub`, on upstream 4897f0762 with
Phase H's prompts, 5,600 requests at the file's default sampling and 800 at
temperature 0, had no crash in its run (6,400 requests), and the run's kernel
log holds no Xid line (PREREGISTRATION.md, "Phase Q results, 2026-12-25"). As
with the phases before it, this does not show that the offsets caused the
earlier crashes: it ran no arm with the offsets.

Phase R, at stock clocks and the default `-ub`, on upstream 4897f0762 with
Phase H's prompts, had no crash in its run (9,600 requests, 4,800 of them with
MTP and two or four in flight), and the run's kernel log holds no Xid line
(PREREGISTRATION.md, "Phase R results, 2026-12-27"). As with the phases before
it, this does not show that the offsets caused the earlier crashes: it ran no
arm with the offsets.
