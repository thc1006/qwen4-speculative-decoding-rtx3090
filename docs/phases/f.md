# F: CUDA graphs and truncated MTP drafts

In Phase E a truncated draft spent more time a step, outside drafting, than
the number of tokens it checked explains. Phase F asked whether that time
goes into rebuilding the compute graph, comparing it with the last one, or
recording it again.

llama.cpp builds a compute graph for each step and reuses the last one when
the step has the same shape. With CUDA graphs on, the backend records a
graph's kernel launches once and replays them. When the graph changes, it
launches the kernels one at a time until the shape has held for a step, then
records again. A truncated draft changes how many tokens the model checks from
step to step. Phase F ran no speculation, depth 1, depth 2 and depth 2 at P
0.3, each with CUDA graphs on and off, and the two depth-2 settings also with
graph reuse off, in ten blocks. In a short pilot, the truncated setting
dropped its recorded graph about 0.29 times per step and the others under
0.04 times.

The card was overclocked in this phase (+100 MHz graphics, +800 MT/s memory),
so do not compare its rates with those of Phases G and later.

The phase gives no registered verdict. Of 134 runs, 48 crashed, all with
speculation. The crash rule fixed before the run excuses these crashes only
if a run without speculation in the same session also had one; none did, so
seven of the eight speculative settings counted as crashing and neither
registered test was judged.

What was measured, over the blocks in which each setting counted: the
truncated setting rebuilt the model's graph on 0.295 of its steps, untruncated
depth 2 on 0.020. Compared with what untruncated drafts take to check as many
tokens, the truncated setting's extra time came to 4.95 ms for each step on
which it rebuilt the graph. With CUDA graphs off that fell to 1.46 ms,
which the analysis counts as llama.cpp rebuilding the graph. Untruncated depth
2 with graph reuse off took 1.91 ms more per step, for the rebuild and the
comparison with the recorded graph together; the analysis assigns the other
3.04 ms of the 4.95 ms (4.95 less 1.91) to launching the kernels one at a time
and recording the graph again. That 3.04 ms was not measured directly. With
CUDA graphs off, no speculation, depth 1 and depth 2 ran at 0.81 to 0.85 of
their rate. [Verdicts and
caveats](../../PREREGISTRATION.md#phase-f-results-2026-12-07),
[report](../../analysis/d_report_f1_20261207_163236.md).
