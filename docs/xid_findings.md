# The Xid 109 hang: what the replay found, 2026-12-07

Diagnostic, not a registered phase. The tool and how to read it are in
`docs/xid_replay.md`; the reports are
`analysis/diag/replay_report_step1_20261207.md` and
`analysis/diag/replay_report_blocking_20261207.md`, from the runs in
`results/diag/`. All runs used main at c077d7f, the `baseline` server of
Phases A to F (no speculation), the clock offsets as in every phase, and no
locked clock.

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

Whether the clock offsets are needed for the hang. A locked clock
(`nvidia-smi -lgc`) would move the card to a lower bin but keep the +100 MHz
graphics offset at every bin, and leaves the +800 memory offset alone, so it
cannot answer this; only a run with the offsets removed can. Nothing here
separates a defect in the MMQ kernel from a card that a defect-free kernel
drives past its margin at these sizes. The size dependence fits either. The
server runs its kernels on one stream here, so `CUDA_LAUNCH_BLOCKING` does not
change their order or let them overlap; it adds a pause after each launch,
which changes the load as much as any timing.

## What follows for the benchmark

Phases A and D to F ran at the default `-ub`, and their crashes have this
hang's signature: an Xid 109 against the server at the start of a prefill, at
the same prompts. Phase B's one Xid 109 was at `launch_mul_mat_q`
(`mmq.cuh:1600`) as here; its other two failures were faults of another kind
(Xid 13 with 31 or 43), which no replay run produced. A later phase can pass
`-ub 128` to all arms to make the hang rare; that changes how prompts are
processed (smaller batches) and has to be registered and its prompt-processing
cost measured before a phase relies on it.
