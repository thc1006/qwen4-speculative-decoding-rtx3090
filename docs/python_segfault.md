# A Python segfault in the test suite

From 2026-12-08 to 2026-12-12 the whole test suite
(`python3 -m unittest discover -q -s tests -t .`) stopped with a segmentation
fault in some runs and passed when run again unchanged. The bench host runs
Debian's Python 3.13.5. A pilot or a run starts with the suite, so a crash
there stops it.

## What was seen

The kernel log holds nine records of a `python3` process ending this way since
2026-12-04, all from 2026-12-08 to 2026-12-10 (later ones were not in the
kernel log that was read):

- seven `segfault at 18 ip 0000000000562f96 ... error 4 in python3.13[162f96,...]`,
  on CPUs 2, 5, 7, 8 and 10;
- two at `ip 0000000000569861` (one a `segfault at 8`, one a `trap stack
  segment`).

Three suite logs kept Python's fault handler output (`PYTHONFAULTHANDLER=1`).
Each ends in the same frame, a generator expression in
`bench/g_prompts.py`'s `server_batches`, reached from three different tests:
`tests/test_g_prompts.py`'s `test_fits_and_avoids` (through
`partial_ubatches`), and `tests/test_phase_g.py`'s
`test_the_pilot_keeps_no_decode_time` and
`test_a_fallback_pilot_is_checked_at_its_own_top_level` (through
`bench/g_control.py`'s `expected_starts`). The line was

    if any(n == pos + o for o in offsets):

inside a loop that runs once per token of a prompt, so a call for a prompt of
113,664 tokens made over a hundred thousand generator expressions.

The same instruction and the same faulting address on five different CPUs,
with nothing in the kernel log about machine checks or memory errors, point to
the interpreter rather than to the hardware. That is an inference: no
symbolized backtrace was taken, and the cause inside CPython was not found.

## What was changed

The line is now `if n - pos in offsets:`, the same test without a generator
expression. `tests/test_g_prompts.py`'s
`test_the_loop_is_the_one_it_replaced` compares `server_batches` with the old
loop, written as a plain loop, for every prompt length up to three batches,
the registered levels and four other batch sizes; two mutations in
`tests/mutate.py` (`SEGV`) are caught by it. Nothing the function returns
changed, so no manifest, prompt file or planning figure changed.

Whether the crashes stop is to be seen in later suite runs; this file is to
record it.
