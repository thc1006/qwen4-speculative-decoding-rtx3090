# E: truncating MTP drafts with p_min

`--spec-draft-p-min P` ends an MTP draft at the first position where the head's
best guess has probability below P. Phase E ran depths 2, 4 and 8 with P at 0.3
and 0.75, against depths 1 and 2 without truncation, in ten blocks.

The card was overclocked in this phase (+100 MHz graphics, +800 MT/s memory),
so do not compare its rates with those of Phases G and later.

No truncated setting was faster than depth 1. At P 0.3 they ran at 0.94, 0.78
and 0.68 of its rate at depths 2, 4 and 8; at 0.75, at 0.77 to 0.79. At depth
2, truncation ran at 0.91 of no truncation at 0.3 and 0.76 at 0.75. Against
untruncated depth 2, the truncated depth-2 settings spent no more time drafting;
their extra time was in the rest of the step. Depth 2 at 0.75 gave the model
fewer tokens to check per step than depth 1 (1.86 against 2), yet took 2.4 ms
longer per step outside drafting. A performance model written before the run
had predicted depth 2 at 0.3 to be faster than depth 1. Phase F looked for
where the time goes.

E has verdicts only because the second no-speculation setting, `baseline-b`,
crashed with an Xid 109 in blocks 0 and 1, which under the crash rule excused
every other Xid 109 in the session. Without it, five settings, untruncated
depth 1 among them, would have counted as crashing and no prediction would
have been scored ([the crashes](../crashes.md#the-crashes)).
[Verdicts and caveats](../../PREREGISTRATION.md#phase-e-results-2026-12-07),
[report](../../analysis/d_report_e1_20261207_065552.md).
