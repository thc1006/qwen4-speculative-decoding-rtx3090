# Pre-registration

Each phase below is written and committed before it runs. Text above a phase's
results is not edited after the run; corrections are appended with a date.

## Host and build (host A)

- `thc1006-debian13`, a KVM guest: 12 vCPUs of an i9-13900 (no SMT exposed), 31 GiB RAM.
- RTX 3090 24 GB, PCI 0000:01:00.0, uuid GPU-f71a8f68-b0bb-670a-6982-a6a37475d18c,
  driver 610.43.02, power limit 420 W (the card's default; it was 450 W until
  2026-12-05, see `HOST_CHANGES.log`).
- llama.cpp `a274a3948fa5c917d54a3f28fe8af74bca513688` (build 12992), CUDA 13.3.73,
  sm_86 only, `build_llamacpp.sh`.
- Weights: `unsloth/Qwen4-35B-A3B-GGUF` at revision
  `85a51187d937d87d799be9a10fa30732ee31432c`, quant UD-IQ4_XS, two files, each checked
  against the sha256 Hugging Face records for it (`fetch_quant.sh`):
  - `-00001-of-00002.gguf` 20,516,282,464 bytes, `513d029c8c267ee07c9d6742dd9958629bb73d4046604524ce3a6734b813120c`
  - `-00002-of-00002.gguf` 11,520,258,240 bytes, `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4`
    (the IQ4_NL engram table, `per_layer_token_embd`)

What was seen before this was written: one smoke run (`smoke.sh`, 2026-12-05
00:26). The server loaded with 19,327 MiB on the card at `-c 8192`; one
256-token greedy request ran twice with identical text at 99.2 and 129.3 tok/s;
an MTP request (`--spec-draft-n-max 1`) accepted 119 of 135 drafted tokens and
its text left the baseline's at character 288.

## Phase L1: baseline decode on host A, no speculation

Instrument: `llama-bench` from the build above, `-o jsonl`. Every invocation uses
`-ngl 999 -fa on -ot per_layer_token_embd=CPU -p 512 -n 128 -r 5` and, unless the
block varies it, `-ctk q8_0 -ctv q8_0 -d 0 -lzm off -t 12` at 420 W. One invocation
measures one condition; the driver is `bench/run_l1.sh`.

Blocks, each in rounds whose order alternates so that drift in the session
falls on every condition alike:

| block | factor | levels | rounds and order |
|---|---|---|---|
| depth | `-d` crossed with K/V type | d 0, 16384, 32768, 65536, 131072; K/V q8_0 and f16 | 2: ascending, descending; the two K/V types alternate within each depth |
| engram | table placement | `-lzm off` (resident in RAM); `-lzm on` (rows read from the file on demand). Every invocation in this block starts after `vm.drop_caches=3`, so both load from disk and differ only in `-lzm` | 2 rounds of A B B A |
| power | `nvidia-smi -pl` | 420, 350, 280, 220 W | 2: descending, ascending |
| threads | `-t` | 12, 8, 4, 2, 1 | 2: descending, ascending |

The unit of analysis is one invocation's mean over its five repetitions
(`avg_ts`). A condition's figure is the mean of its invocations, with a 95 %
t-interval over invocations. Contrasts are ratios to the reference level
(d 0 for the same K/V type, RAM, 420 W, 12 threads); for the engram and power blocks the interval
comes from the invocations paired within a round.

Predictions, written before the run:

1. tg128 at d 0, 420 W lies between 120 and 145 tok/s. The only published
   single-3090 llama-bench figure is 133.82 ± 0.07 (cpuchip/qwen4-3090, b12973,
   CUDA 12.6, power limit not stated), and the smoke run's second request ran at
   129.3 through the server.
2. tg128 falls with depth for both K/V types, and faster with q8_0: at
   d 131072, q8_0 keeps between 35 % and 65 % of its d 0 rate and f16 keeps
   between 70 % and 95 %. The one comparable measurement is an RTX 5090 Laptop
   on master with the same quant, where q8_0 went from 145.65 to 70.25 (48 %)
   and f16 from 153.53 to 125.38 (82 %); the PR that reports it (llama.cpp
   #33682, open on 2026-12-05) traces the q8_0 loss to the masked attention path
   that this build still uses.
3. Reading the engram table on demand costs less than 5 % of tg128 against
   keeping it resident. Two reports put the gap at about 1.5 % and 2.5 %
   (tonyd2wild/Qwen4-35B-A3B-DGX-Spark; a Hacker News comment, 79 against
   81 tok/s), and a third gave overlapping ranges (llama.cpp #33673).
4. At 220 W, tg128 keeps at least 80 % of its 420 W rate, and pp512 loses a
   larger fraction than tg128 does.
5. The threads block is exploratory: the engram rows are gathered on the CPU,
   and no published figure says whether that is ever the bottleneck. No
   direction is predicted.

A condition that fails to run (out of memory, crash) is recorded as that outcome
and is not retried silently. Nothing else on the host runs during the phase: the
driver holds `.gpu-in-use.lock` and refuses to start if the card has another
process or the load average is above 1.

### Addendum to L1, 2026-12-05, written while the depth block runs and before any of its output was read

What had been seen when this was written: the console line (pp512 and tg128
means) of every invocation in the engram, power and threads blocks, and the
per-repetition samples of four of them. Nothing from the depth block.

**A correction to the engram block's description.** It calls `-lzm off`
"resident in RAM". It is not. Read at a274a3948: with mmap (the default load
mode) a CPU-placed tensor is backed directly by the file mapping, which is
`MAP_SHARED, PROT_READ` (`src/llama-model.cpp:2046-2066`,
`src/llama-mmap.cpp:711,721`); `-lzm off` only adds `MAP_POPULATE` and
`POSIX_MADV_WILLNEED` at load (`src/llama-mmap.cpp:714,719,739-742`) and locks
nothing. The pages are clean and the kernel may evict them. The two files of
this quant are 32.0 GB and the host has 31 GiB, so they cannot both stay in the
page cache. `-lzm on` uses the same mapping, marks the table's range
`POSIX_MADV_RANDOM`, and prefetches the rows each ubatch needs with
`MADV_WILLNEED` (`src/llama-mmap.cpp:1063-1133`). The block therefore compares
two ways of reading the table through the page cache, not RAM against disk.
A table that is actually resident needs `--load-mode none` or `mlock`.

**Decision rules,** which the registration left unstated:

- Prediction 1 is judged on the mean tg128 of the invocations that use the
  default arguments and did not drop the page cache: power 420 W, threads 12,
  and depth 0 with q8_0, six invocations. Four of the six had been seen.
- Predictions 2, 3 and 4 are judged on the point estimate of the ratio. The
  95 % intervals are reported beside it; with two rounds they have one degree
  of freedom and are too wide to decide anything, which the registration
  should have foreseen.
- In the depth block the ratio is a ratio of means. In the engram and power
  blocks it is the mean of the per-round ratios. The threads block's ratios are
  exploratory, as prediction 5 says.

**Two defects found before the depth output was read.** `analysis/l1_report.py`
split the condition name `d0_q8_0` on every underscore and would have stopped
before printing any depth ratio; it now splits once. `bench/run_l1.sh` does not
check that `vm.drop_caches` succeeded; the engram block ran first, while the
`sudo` credential checked at start was fresh, and its invocations loaded in 47
to 52 s against 37 to 39 s for the same arguments in the power block, but
nothing recorded proves the cache was dropped.

### L1 results, 2026-12-05

Run `results/l1_20261205_004021`: 46 invocations, all exited 0. Report:
`analysis/l1_report_l1_20261205_004021.md`, written by `analysis/l1_report.py`.
The verdict section of that script was added after the run, to compute the
rules the addendum fixed before the depth output was read.

| prediction | measured | verdict |
|---|---|---|
| 1. tg128 at this phase's default arguments (`-lzm off`) in 120 to 145 | 109.67 (mean of 6) | fails |
| 2. tg128 falls with depth, q8_0 | below d 0 at every depth | holds |
| 2. tg128 falls with depth, f16 | 1.088, 1.094, 1.032 of d 0 at d 16384, 32768, 65536 | fails |
| 2. q8_0 at d 131072 keeps 0.35 to 0.65 of d 0 | 0.571 | holds |
| 2. f16 at d 131072 keeps 0.70 to 0.95 of d 0 | 0.897 | holds |
| 3. lazy / ram tg128 at least 0.95 | 1.069 | holds |
| 4. 220 W keeps at least 0.80 of tg128 | 0.853 | holds |
| 4. pp512 loses more than tg128 at 220 W | 0.849 against 0.853 | holds |

What these verdicts do not establish. Each of the following was seen after
the run and was not predicted.

- **Invocations with identical arguments disagree.** The six behind prediction
  1 ran at 104.81 to 113.37 tok/s for tg128 and their pp512 at 1162.82 to
  1930.48. The four `-lzm on` invocations ran at 115.56 to 116.73 and 1500.75
  to 1513.97. Every invocation except those four used `-lzm off`. The
  likeliest cause is the page cache. Under `-lzm off` both files are read in at
  load (29.84 GiB, more than the 23.59 GiB available when the run started,
  though less than the host's 31.28 GiB), and the table is then read
  through evictable mapped pages with no per-ubatch prefetch; during decode only
  the 11.5 GB table needs to stay cached, and 25.3 GB was available when the
  run started. Whether its pages are evicted during the timed tests is what L2
  tests. This run recorded no page-fault or memory pressure counts.
- **The depth ratios mix depth with cache state.** f16 ran faster at d 16384
  and d 32768 than at d 0 (ratios 1.088 and 1.094), and pp512 was 1.2 to 2.5
  times faster at every nonzero depth than at d 0, which depth cannot cause.
  llama-bench fills the depth with random tokens before the timed tests, which
  reads table rows into the page cache that the d 0 invocations never had. The
  q8_0 and f16 ratios at d 131072 match prediction 2's ranges, its first
  sentence fails for f16, and none of these is a clean measurement of depth.
- **Prediction 4's second half is decided by 0.004**, against invocation-to-
  invocation differences of more than 0.1. It carries no information.
- **Threads (exploratory).** pp512 depends on the thread count: 648.35 at one
  thread, 1913.85 at eight, 1546.65 at twelve, where one of the two
  twelve-thread invocations ran at 1162.82. tg128 stayed between 104.81 and
  117.29 at every count. At a274a3948 the table's `get_rows` runs on the CPU and
  splits rows across threads only when a batch is large, so a single decoded
  token uses one thread.
- **llama-bench feeds random token ids** (`tools/llama-bench/llama-bench.cpp`
  lines 2152, 2154 and 2190 at a274a3948), so the table is read uniformly at
  random. Real text repeats n-grams. How the table is read when the model
  generates real text was not measured here.

### Erratum to the L1 addendum, 2026-12-05

Two source citations in the addendum are off. `src/llama-mmap.cpp:714` is
`POSIX_FADV_SEQUENTIAL`; `MAP_POPULATE` is at line 719, which the addendum also
cites. `POSIX_MADV_RANDOM` for the lazy range is at line 745, not within
1063-1133, which is the per-row `MADV_WILLNEED` prefetch. The addendum is left
as it was pushed, since its commit time is the record that it preceded the
depth output.

The addendum's sentence "The two files of this quant are 32.0 GB and the host
has 31 GiB, so they cannot both stay in the page cache" compares decimal GB
with binary GiB. The files are 32,036,540,704 bytes, 29.84 GiB; the host has
31.28 GiB. What they exceeded was the memory available, 23.59 GiB when L1
started, not the total. The L1 results above were corrected the same way after
review; their first version made the same comparison.


## Phase L2: how the n-gram table is read, and what the page cache does to it

Registered 2026-12-05, after L1's results and before L2 runs. L1 found that
llama-bench invocations with identical arguments differed by 8.2 % in tg128 and
66.0 % in pp512 when the table was read with `--lazy-mode off`, while the four
with `--lazy-mode on` agreed to within about 1 %. The source at a274a3948 says
both read the table through the file mapping, and the two files (32.0 GB)
exceed the host's RAM (31 GiB). L2 tests whether page-cache eviction is the
cause, against a condition that holds the table in anonymous memory.

What was seen before this was written, besides L1: one invocation of the
`mmap_lzmoff` condition, run while testing the driver's interrupt handling
(set aside, not part of L2): pp512 1948.56, tg128 117.01, 15,077 major faults
in the process, 3.94 GB of the table in the page cache before it and 10.27 GB
after, 5,753,090 file refaults and 4.8 s of full memory stall on the host
during it.

Conditions, all with `-ot per_layer_token_embd=CPU`:

| name | flags | the table |
|---|---|---|
| mmap_lzmoff | `-lm mmap -lzm off` | file mapping, prefetched once at load, evictable |
| mmap_lzmon | `-lm mmap -lzm on` | file mapping, rows prefetched per ubatch, evictable |
| read_lzmoff | `-lm none -lzm off` | read into anonymous memory at load; this host has no swap |

Every invocation: `llama-bench -ngl 999 -fa on -ctk q8_0 -ctv q8_0 -d 0 -p 512
-n 128 -r 5 -t 8`, pinned with `taskset -c 0-7`. The GPU telemetry sampler runs
on vCPU 11 at idle priority. Nothing else is run on the host during the phase.
Six rounds; each round is one of the six orders of the three conditions, so
each condition runs six times, twice in each position, and within a round
follows each other condition twice. No page cache is dropped: the phase measures the cache
as running the conditions leaves it. Driver: `bench/run_l2.sh`.

Recorded per invocation, before and after: `/proc/vmstat` (pgmajfault,
workingset_refault_file), `/proc/pressure/memory`, `/proc/meminfo`, `fincore` of
both files, GPU state; and GNU time's count of the process's major faults.
Reading: `analysis/l2_report.py`. Point estimates decide.

Predictions:

1. The tg128 spread (max / min - 1 over a condition's six invocations) of
   `mmap_lzmoff` is more than twice that of each other condition.
2. The mean count of process major faults is highest for `mmap_lzmoff`.
3. Mean tg128 of `read_lzmoff` is at least that of `mmap_lzmoff`.
4. Exploratory, no direction registered: the rank correlation of tg128 with the
   process's major faults within `mmap_lzmoff`.

If 1 and 2 both fail, page-cache eviction does not explain L1's spread under
these conditions, and that is what will be reported. Major faults are counted
over the whole process, load included; they cannot separate the timed tests
from the load.

### L2 results, 2026-12-05

Run `results/l2_20261205_012903`, 01:29:06 to 01:36:33: 18 invocations, all exited 0.
Report: `analysis/l2_report_l2_20261205_012903.md`. Its ratio section was added
after the run and is descriptive.

| condition | tg128 mean | tg128 range | pp512 mean | pp512 spread | process major faults, mean |
|---|---|---|---|---|---|
| mmap_lzmoff | 113.49 | 109.66 to 114.91 (4.8 %) | 1733.60 | 29.7 % | 19,199 |
| mmap_lzmon | 118.19 | 115.97 to 119.82 (3.3 %) | 2025.73 | 26.5 % | 536 |
| read_lzmoff | 134.13 | 133.82 to 134.42 (0.4 %) | 4774.75 | 3.0 % | 860 |

| prediction | measured | verdict |
|---|---|---|
| 1. tg128 spread of mmap_lzmoff more than twice each other's | 4.8 % against 3.3 % and 0.4 % | fails |
| 2. mmap_lzmoff has the most process major faults | 19,199 against 536 and 860 | holds |
| 3. read_lzmoff tg128 at least mmap_lzmoff's | 134.13 against 113.49 | holds |
| 4. (exploratory) rank correlation, tg128 against major faults, within mmap_lzmoff | -0.77, n 6 | |

What this shows and what it does not:

- **Reading the table from anonymous memory was faster and steady.**
  `read_lzmoff` ran tg128 at 1.135 times and pp512 at 2.357 times the
  `mmap_lzmon` rate, which is llama.cpp's default path for this table, and
  1.182 and 2.754 times `mmap_lzmoff`. Its six tg128 values lie within 0.4 %.
- **Other work ran on the host during the phase**, against the registration's
  "nothing else is run". A code-review process started before the run was
  still working through its first invocations and until about invocation 9
  (gh, git and curl reading this repository and GitHub). Files were edited
  during invocation 6. During invocation 8 a git worktree was created (01:32:09)
  and `analysis/l1_report.py` was run over L1's files; during invocation 10 two
  commits were made (01:33:14). Which invocations were affected, and by how
  much, cannot be told from what was recorded.
- **The report's sensitivity section** leaves out invocations 8 to 10, which
  span the timestamped activity (01:32:09 in invocation 8 to 01:33:14 in
  invocation 10). Without them `mmap_lzmoff`'s tg128 spread is 0.9 %
  instead of 4.8 %, and the condition means move by at most 0.8 % in tg128 and
  3.2 % in pp512. That does not isolate the other work. The two slowest
  `mmap_lzmoff` invocations in pp512, 6 and 8 (8 is also its slowest in
  tg128), are the only two of that condition that ran straight after
  `read_lzmoff`, which takes about 12 GiB of anonymous memory, and they started
  with the least of the first model file cached of any `mmap_lzmoff`
  invocation (8.08 and 4.47 GB of its 20.52 GB). What ran beside invocation 6 was file edits
  and, possibly, the review process.
- **In pp512 both mapped conditions varied and the copy did not**: 29.7 % and
  26.5 % against 3.0 % (19.4 % and 26.5 % without invocations 8 to 10). In
  tg128 `mmap_lzmon` varied by 3.3 %. Prediction 1 fails with or without
  invocations 8 to 10. `mmap_lzmon` prefetches with `MADV_WILLNEED`, which
  starts reads that the major-fault count does not include, so prediction 2's
  counts understate its disk reads.
- **The page cache did not hold the table between invocations.** Before an
  invocation `fincore` found 1.74 to 10.18 GB of the 11.52 GB table cached,
  and each condition left a different amount for the next. The orders balance
  that across conditions; they do not remove it.
- **On this host only.** A KVM guest with 31.28 GiB RAM, no swap, and 4.9 GiB (`df -h`) of
  RAM-backed `/tmp` used by other work. `read_lzmoff` held the table in
  process memory: GNU time's maximum resident set was 12,469,668 to
  12,568,280 KiB (11.89 to 11.99 GiB). A host with more free RAM may cache
  the mapped table fully, and the gap would then shrink; that was not
  measured.
- **Random tokens.** llama-bench draws token ids at random, so the table is read
  uniformly. Real text reuses n-grams, which favours any cache. Phase L4 is to
  replay real text.
- **Not comparable with cpuchip/qwen4-3090's** tg128 133.82 ± 0.07 and pp512
  4,045 on another RTX 3090: that is Q4_K_M, not UD-IQ4_XS, with the table read
  lazily through the mapping (its README), the f16 cache llama-bench defaults
  to, llama.cpp b12973 and another host. The closest condition here,
  `mmap_lzmon`, ran at 118.19 and 2,025.73.

### Erratum to the L2 registration, 2026-12-05

The registration says "the two files (32.0 GB) exceed the host's RAM
(31 GiB)". That compares decimal GB with binary GiB: the files are 29.84 GiB and
the host has 31.28 GiB. They exceed the memory available (23.73 GiB before
L2's first invocation, `MemAvailable` in its `.pre` file), not the total. The
registration is left as it was pushed.

## Phase L3: can other work share the host, and does the sampler matter

Registered 2026-12-05, after L2 and before L3 runs. Later phases are to run the
benchmark on vCPUs 0-7 and do other work (tests, git, editing) on vCPUs 8-11.
This is a KVM guest: the hypervisor maps vCPUs to physical cores, the guest
sees one 16 MiB L3 that is QEMU's default rather than the host's, and it has no
performance counters, so whether 8-11 interfere with 0-7 can only be measured.
L3 measures it, and whether the 1 s GPU telemetry sampler every phase runs
changes the result.

Every invocation: `llama-bench -ngl 999 -fa on -ot per_layer_token_embd=CPU
-ctk q8_0 -ctv q8_0 -d 0 -p 512 -n 128 -r 5 -t 8 -lm none -lzm off`, pinned with
`taskset -c 0-7`: L2's steadiest condition. The 1 s sampler runs on vCPU 11 at
idle priority unless a condition says otherwise. Each condition's load starts
10 s before llama-bench and stops after it; 5 s separate invocations.

| condition | during the invocation |
|---|---|
| N, N2 | vCPUs 8-11 idle (N2 repeats N, for the noise floor) |
| C | `stress-ng --cpu 4` on vCPUs 8-11 |
| M | `stress-ng --stream 4` on vCPUs 8-11 (memory bandwidth) |
| R | the tests and `tests/mutate.py` in a loop on vCPUs 8-11, in a user scope with `MemoryMax=6G`, temporary files on disk |
| P | `stress-ng --cpu 8` on vCPUs 0-7, the benchmark's own: the positive control |
| T0 | the 1 s sampler stopped |
| TF | an extra `nvidia-smi -lms 10` sampler on vCPU 11 |

Eight rounds, each a random order of the eight conditions, seed 20261205,
written to `schedule.tsv` before the first invocation. Driver:
`bench/run_l3.sh`; reading: `analysis/l3_report.py`.

Analysis: in each round, the ratio of each condition's llama-bench `avg_ts` to
N's; over the eight rounds, the mean log ratio and its 90 % t-interval (two
one-sided tests at 5 %). A condition is equivalent to N when the whole
interval lies within 0.98 to 1.02. Recorded per invocation: steal time on
vCPUs 0-7 and whether the load was still running when the benchmark ended. No
invocation is excluded.

Predictions:

1. N2 is equivalent to N in tg128 and pp512.
2. C is equivalent to N in both.
3. M is equivalent to N in tg128. pp512 under M is exploratory: the table's
   rows are gathered on the CPU during prompt processing, and memory bandwidth
   may matter there.
4. R is equivalent to N in both.
5. P is slower than 0.98 of N (the interval's upper end below 0.98) in both. If
   it is not, the design cannot see interference and predictions 1 to 4 and 6
   carry no information.
6. T0 is equivalent to N in both.
7. TF is exploratory.

Decision fixed now: later phases do other work on vCPUs 8-11 during
measurements only if predictions 2, 4 and 5 hold; if prediction 3's pp512
fails, memory-heavy work (builds) waits for the gaps between phases.

### L3 revised before its run, 2026-12-05

The registration above was pushed at 02:26:40. A run under it started at
02:27:17 and was stopped by TERM after seven invocations, so that two reviews
of the design and the code could come first; it is set aside in
`results/set_aside/l3_20261205_022717` and is not part of L3. What was seen of
it: the console lines of its first three invocations (C: pp512 4822.34, tg128
134.17; N2: 4666.25, 134.35; T0: 4801.63, 134.01). The reviewers read its files
for their format: one quoted the R load's log (23 tests in 0.16 s), and one
noted from its index.tsv that the P invocation took 35 s and the M invocation
24 s against 19 to 20 s for the others. A third, checking the revised driver,
read its console and so saw pp512 and tg128 for invocations 4 to 7 (TF, R, M,
P); that console is kept with the set-aside run. This
revision replaces the design, analysis, predictions and decision above; the
text above is left as it was pushed.

What the reviews found, and what changed:

- The driver signalled a process group, and GNU `timeout` moves llama-bench
  into a group of its own, so a TERM would have left llama-bench running after
  the locks were removed. It now signals the whole session, then KILLs what is
  left after 10 s; this was tested with a TERM in the middle of an invocation.
- Nothing checked that a load was doing work. The busy fraction of the load
  vCPUs over each invocation is now recorded and required.
- The sampler ran at idle priority on vCPU 11, which the loads also used, so
  under load it could starve and the conditions would mix with T0. Loads now
  use vCPUs 8-10 and the sampler has vCPU 11 alone.
- One reference per round put its noise into every ratio; ten rounds and a
  reference of N and N2 together replace eight and N alone.
- +/-2 % for tg128 is about nine standard deviations of L2's copied-table
  condition and would call a 1.5 % slowdown equivalent.
- P, eight CPU-bound workers on the benchmark's own vCPUs, shows the pipeline
  can see contention but not that it can see effects near the bound; a weak
  control is added.
- 10 s of load before the benchmark and 5 s between invocations were short of
  a sustained load and left the previous condition's heat in the next.
- The registration did not say what happens when an invocation fails, how R
  stands for other work, or how later phases keep other work off vCPUs 0-7.
- The 10 ms sampler (TF) is dropped: the question is the 1 s sampler.

**Design as revised.** Every invocation: `llama-bench -ngl 999 -fa on -ot
per_layer_token_embd=CPU -ctk q8_0 -ctv q8_0 -d 0 -p 512 -n 128 -r 5 -t 8 -lm
none -lzm off`, pinned with `taskset -c 0-7`. The 1 s sampler runs on vCPU 11
at idle priority, alone. A condition's load starts 30 s before llama-bench and
stops after it; 15 s separate invocations.

| condition | during the invocation | vCPUs 8-10 busy |
|---|---|---|
| N, N2 | nothing else | at most 0.10 |
| C | `stress-ng --cpu 3` on vCPUs 8-10 | at least 0.90 |
| M | `stress-ng --stream 3` on vCPUs 8-10 (memory bandwidth) | at least 0.90 |
| R | `python3 -m unittest -q tests.test_runner_vendored tests.test_qwen4_runner` then `python3 tests/mutate.py`, in a loop, on vCPUs 8-10, in a user scope with `MemoryMax=6G` (checked to be applied), temporary files on disk | at least 0.20 |
| P | `stress-ng --cpu 8` on vCPUs 0-7, the benchmark's own: a sanity check | at most 0.10 |
| W | `stress-ng --cpu 1 --cpu-load 20` on vCPU 7: a weak control | at most 0.10 |
| T0 | the 1 s sampler stopped | at most 0.10 |

Busy is the share of time vCPUs 8-10 were neither idle, in iowait, nor stolen
by the hypervisor, between `/proc/stat` snapshots taken just before and just
after llama-bench. P's and W's loads are checked only for running, since they
are on the benchmark's own vCPUs.

Ten rounds, each a random order of the eight, seed 20261205, written to
`schedule.tsv` first. An invocation counts when it exits 0, its load (if any)
is still running at its end, the sampler is running (except under T0),
llama-bench wrote its two rows, and vCPUs 8-10 were as busy as the table
says. One that does not count
is run again once at the end of its round; the last counted attempt is used,
and a condition with none in a round is missing from that round. Steal time and
pressure stall information are recorded and described, not used to exclude.

**Analysis.** In each round the reference is the geometric mean of N and N2, or
whichever counted; a round with neither is void. For each condition, the mean
log ratio to the reference and its 90 % t-interval over the rounds (the two
one-sided tests at 5 %). N2 is compared with N directly. Equivalent: the
interval within 0.99 to 1.01 for tg128 and 0.98 to 1.02 for pp512. Slower: the
interval's upper end below the lower bound. The bounds are a choice made
here, not derived: interference smaller than 1 % in tg128 or 2 % in pp512 is
treated as negligible for this repository's later comparisons, and anything
larger is to be avoided by keeping other work off the host. pp512 gets the
wider bound because it is the noisier test (3.0 % spread in L2's copied-table
condition against 0.4 % for tg128). No verdict is computed from a run that is
incomplete: no `RUN_COMPLETE` file from the driver, a scheduled invocation
that never ran, fewer than ten rounds, an interrupted invocation, or a dry
run. Reading: `analysis/l3_report.py`.

**Predictions.**

1. N2 is equivalent to N in both tests.
2. C is equivalent in both.
3. M is equivalent in tg128; M in pp512 is exploratory.
4. R is equivalent in both. The standard deviation of its log ratios is
   reported beside N2's as a description of burstiness, not judged: N2's ratio
   is to N alone and R's to the mean of N and N2, so the two are not on the same
   scale.
5. P is slower in both. If it is not, nothing in this phase is evidence. P
   shows only that a large effect is seen; that a small one would be is
   shown, or not, by how narrow the intervals are.
6. Exploratory: whether W's interval excludes 1, in each test. W is there to
   show how small an effect this design resolves; it decides nothing.
7. T0 is equivalent in both.

**Decision.** If prediction 5 or 1 fails, no other work runs during later
measurements. Otherwise, other work may run during measurements on vCPUs 8-10,
started with `taskset -c 8-10`, if predictions 2 and 4 both hold (R kept the
vCPUs 0.33 busy in the driver's dry runs, where llama-bench was replaced by
`sleep`; C fills them); builds only if, in addition, M is
equivalent in both tests. No agents run during measurements in any case, since
their tools are not confined to vCPUs 8-10.
If prediction 7 fails, later phases keep the sampler, as every phase so far
has, and say so.

### L3 results, 2026-12-05

Run `results/l3_20261205_025955`, 02:59:55 to 04:31:59, under the revised
design: 82 invocations, 80 counted. Report:
`analysis/l3_report_l3_20261205_025955.md`. The driver wrote `RUN_COMPLETE`
and every scheduled invocation ran, so the report gives verdicts. The last
commit of the revision, 21b2d65, was made at 02:59:53 and reached GitHub at
02:59:55, the second the driver started; the first llama-bench began at
03:00:27.

Two invocations did not count: 29 (C, round 4) and 34 (N, round 5). Both
aborted with CUDA's "unspecified launch failure", and the kernel logged Xid 109
(CTX SWITCH TIMEOUT) against llama-bench's process at 03:32:06 and 03:37:50,
inside them. Both were run again at the end of their round and counted. The
host logged the same Xid three times on 2026-11-26 under other programs, and
none during L1 or L2. Xorg also holds a context on this GPU; whether it is
involved was not tested.

Ratio to the round's reference (N2: to N), mean over ten rounds and 90 %
interval:

| condition | tg128 | interval | pp512 | interval |
|---|---|---|---|---|
| N2 | 0.9995 | 0.9976 to 1.0014 | 1.0009 | 0.9975 to 1.0042 |
| C | 0.9997 | 0.9976 to 1.0018 | 0.9984 | 0.9948 to 1.0020 |
| M | 0.9932 | 0.9919 to 0.9945 | 0.9698 | 0.9536 to 0.9863 |
| R | 0.9993 | 0.9984 to 1.0002 | 0.9848 | 0.9715 to 0.9983 |
| P | 0.9106 | 0.9075 to 0.9137 | 0.8829 | 0.8617 to 0.9047 |
| W | 0.9996 | 0.9986 to 1.0005 | 0.9565 | 0.9396 to 0.9737 |
| T0 | 0.9983 | 0.9976 to 0.9991 | 0.9869 | 0.9757 to 0.9982 |

| prediction | verdict |
|---|---|
| 1. N2 equivalent to N in both | holds |
| 2. C equivalent in both | holds |
| 3. M equivalent in tg128 | holds |
| 4. R equivalent in both | fails (pp512) |
| 5. P slower in both | holds |
| 6. (exploratory) W's interval excludes 1 | tg128 no, pp512 yes |
| 7. T0 equivalent in both | fails (pp512) |

M in pp512, exploratory: not equivalent.

The registered decision: predictions 1 and 5 hold and 4 fails, so other work
does not run on vCPUs 8-10 during later measurements, and builds do not either
(they also needed M equivalent in both tests, and it is not in pp512).
Prediction 7 fails, so later phases keep the 1 s sampler and state that it was
not shown to leave pp512 unchanged. No agents run during measurements.

What this shows and what it does not:

- **tg128 stayed within the +/-1 % bound in every condition but P**, eight
  CPU-bound workers on the benchmark's own vCPUs, which cost 8.9 %. Within
  the bound it still moved: M's interval (0.9919 to 0.9945) lies wholly
  below 1, and its ten tg128 values (132.95 to 134.20) are all below N's
  (134.35 to 135.06). T0's interval (0.9976 to 0.9991) also lies below 1. The
  widest interval of the others, C's, runs from 0.9976 to 1.0018.
- **Most of the pp512 shortfall in M, R, T0 and W is occasional slow
  repetitions.** llama-bench
  ran pp512 five times per invocation. `analysis/l3_dips.py`, written after
  the run and deciding nothing, takes as slow a repetition below 4,373 tok/s,
  0.9 of the median N and N2 repetition (4,858.6). Outside W and P, 13 repetitions
  were slow, at 3,726 to 4,137, and all others ran at 4,580 to 4,913. The 13
  fell in 10 of the 30 invocations of M, R and T0 and in none of the 30 of N,
  N2 and C. In rounds 1 to 8, 4 of the 24 M, R and T0 invocations had one;
  in rounds 9 and 10, all six did, and the six N, N2 and C invocations of
  those rounds had none. W had 11 slow repetitions in 7 of its 10
  invocations.
- **Without the slow repetitions** (same script), R's pp512 ratio is 0.9978
  (0.9949 to 1.0008) and T0's 0.9976 (0.9942 to 1.0010), both equivalent; for
  those two the failure is the slow repetitions. M's is 0.9909 (0.9868 to
  0.9951) and W's 0.9920 (0.9872 to 0.9969): within the bound, but below 1, so
  M and W also shifted pp512 by about 1 %.
- **The slow repetitions do not follow how busy vCPUs 8-10 were**: C kept them
  fully busy and had none; T0 left them idle and had three. What caused them,
  and whether their uneven spread over conditions is chance, this run does
  not say; the spread was noticed after the run. A slow repetition lost 18
  to 32 ms. Steal on vCPUs 0-7 is summed over the eight vCPUs in ticks of
  10 ms: had all eight been taken that long, it would have grown by 14 to 26
  ticks, and the ten invocations with a slow repetition had 0 to 2. In 75
  and 80 it did not grow at all, so no vCPU lost as much as 10 ms to the
  hypervisor there; in 49 and 82, with two slow repetitions each, it grew by
  one tick. Elsewhere, steal on one or two vCPUs could not be told from the
  0 to 5 ticks of invocations outside W and P without a slow repetition. CPU
  pressure, a total over the invocation, was 24 to 81 ms in the ten and 17
  to 96 ms in those others, so it could not separate one either.
- **With the sampler stopped (T0) both ratios lie below 1, not above**:
  pp512 at 0.9869 (0.9757 to 0.9982) and tg128 at 0.9983 (0.9976 to 0.9991).
  Without its three slow repetitions pp512 is 0.9976 (0.9942 to 1.0010), an
  interval that includes 1.
- **W, 20 % of one benchmark vCPU, cost 4.4 % in pp512**, most of it in slow
  repetitions (above), and its tg128 interval includes 1.
- **R is light work.** It kept vCPUs 8-10 0.332 to 0.339 busy and was not
  killed under its 6 GiB cap; its peak memory was not recorded. The SD of its
  pp512 log ratios was 0.0235 against N2's 0.0058 (tg128: 0.0016 against
  0.0033); the two are not on the same scale (see the revision).
- **Memory pressure** (PSI full, `analysis/l3_dips.py`) totalled 37 to 237 ms
  per invocation, highest in N, N2 and T0 (163 to 237) and lowest in P (37 to
  55).
- **Activity on vCPUs 8-10 that no condition explains.** In the conditions
  that leave those vCPUs idle, their busy fraction was 0.000 to 0.008, except
  0.015 to 0.030 in invocations 32, 34, 36, 37, 38, 40, 43 and 44 (03:35 to
  03:49, after the first Xid) and 0.022 in 50 (below). Invocation 42, at
  03:46, read 0.001. All are under the 0.10 ceiling, so none was excluded
  for it (34 did not count because it aborted). What ran is not known.
- **Other activity on the host.** No command was started from the Claude Code
  session that launched the run between the launch (02:59:55) and the end;
  the git reflog has no entry in that time; and the system journal holds only
  the driver's own entries (stress-ng, its user scopes, the power-limit reset
  at the end) and the two Xid lines. Commands typed in another terminal would
  appear in none of these. Two processes did work unasked. The launching
  session wrote a summary for its terminal at 03:03:03, between invocations
  3 and 4, and compacted its conversation, a request to a remote API and a
  write to its transcript, from about 03:53:55 to 03:55:43: over all of
  invocation 49 (M, round 6) and most of 50 (N2, round 6). Invocation 49 is
  one of the ten with slow repetitions; 50 has none, and its vCPUs 8-10 read
  0.022 busy. None of the other nine has a recorded event beside it. An idle
  Claude Code session in another directory, open since 2026-11-26, appended
  session metadata to its transcript at 03:56:01, between invocations 50 and
  51, and recorded no messages; sampled at 04:34, it used
  0.02 s of CPU in 20 s. Neither process was pinned away from vCPUs 0-7. How
  later phases keep the launching session quiet is for their registrations;
  L3 does not settle it.

### Erratum to the L1 and L2 results, 2026-12-05

Found while writing L3's results. Throughout L1 and L2, as in L3, three
things not listed in those sections were present on the host: Xorg's context
on the GPU, the idle Claude Code session in another directory, and the Claude
Code session that launched the runs. The L2 results list the review process,
the edits, the worktree, the run of `analysis/l1_report.py` and the commits
that came from that session; whether these three did other work during L1 or
L2 was not checked.

### Erratum to the L3 revision, 2026-12-05

The revision says the first registration "was pushed at 02:26:40". That is
the time of its commit, 262f47d; the push reached GitHub at 02:26:42. Both are
before the set-aside run started at 02:27:17.

## Phase A: MTP speculative decoding by draft depth

Registered 2026-12-05, after L3 and before any Phase A data except the smoke
test of 2026-12-05 00:26. That test ran one server without speculation and
one with MTP at draft depth 1, each answering a code prompt with thinking off,
`top_k` 1, 256 tokens, an 8,192 context and the table mapped and prefetched at
load. Without speculation the first request ran at 99.21 tok/s and the second
at 129.32; with MTP the first ran at 122.26, acceptance 119 of 135. It does
not measure the MTP effect: the baseline's second request was 30 % faster than
its first, more than the gap between the two first requests.

**Question.** How much speculative decoding with the MTP head embedded in the
Qwen4 GGUF changes decode throughput on this RTX 3090, at draft depths 1 to 4,
and which depth later phases should use.

**How this design was reached.** A first draft was reviewed twice and the
server at a274a3948 was read for what the arms would do. What changed:

- The blocks were the unit. At temperature 0 an arm's text for a prompt is
  fixed, so repeating blocks repeats the same text; on synthetic data with no
  true effect the first analysis called one depth faster and three slower.
  The prompts are now a unit too, and both enter the interval (below).
- Requests carried `logprobs`, with which the server copies and partially
  sorts the whole vocabulary's logits for every generated token
  (`tools/server/server-common.cpp:1832`), inside the timed decode. They are
  off; the identity of outputs is checked on the text.
- The server opens four slots unless told (`-np`), keeps a prompt cache, gives
  the draft context an f16 cache whatever the target's is, and with `-v`
  formats more log lines per token for a speculative arm than for a plain one.
  All are now set for every arm, and the log level is 4, the lowest that still
  prints the lines the runner reads for its identity check and the drafting
  counters (`common/common.cpp:424`, `common/speculative.cpp:3749`).
- Thinking left to the chat template runs at effort "high". The estimand now
  says so.
- The fastest depth was the highest mean, with no control for four depths and
  no rule for a tie. Both are now fixed in advance.
- A crash counted against its depth even when the host caused it (L3 had two
  Xid 109 aborts in 82 invocations). A crash with an Xid 109 against its server
  is now a host fault, and every crashed or collapsed arm-run is run once more.
- The noise floor compared prompts and could hardly fail, since the two
  baselines' timing offsets are shared by all their prompts. It now compares
  blocks.
- There were no predictions, and the pilot would have shown a depth's rate
  before they existed.

**Server.** `llama-server` at a274a3948, one per arm-run, started by
`bench/retest_runner.py` and pinned to vCPUs 0-7 with `-t 8 -tb 8 --parallel 1`:
`-ngl 999 -c 16384 --jinja -fa on -ctk q8_0 -ctv q8_0 --no-webui -lv 4 --fit
off -ot per_layer_token_embd=CPU --load-mode none --lazy-mode off -cram 0
--no-cache-prompt -ctkd f16 -ctvd f16 --spec-draft-p-min 0
--spec-draft-sampling greedy`. The MTP arms add `--spec-draft-n-max N
--spec-draft-n-min 1 --spec-type draft-mtp` for N = 1 to 4. The arms' argv
differ only there. Inside the server the MTP arms also create a draft context
and set the target's recurrent-state rollback to N with `rs_replay` on
(`common/common.h:418-428`, `src/llama-context.cpp:186-197`); that is part of
what is measured. No variable that llama.cpp, ggml or CUDA reads reaches the
server from the operator's shell (the driver unsets `LLAMA_*`, `GGML_*`,
`CUDA_*`, `BENCH_*` and `MODEL_*` before setting its own). Upstream issue
#33673 reports an illegal memory access with MTP at depth 2 or more on this
model; it was first seen with two slots and has since been reproduced with
one. A crash here at depth 2 to 4 may be that bug, and it counts against its
depth.

**Requests.** MT-Bench's first turns, the five lowest question_ids in each of
its eight categories, 40 prompts (`BENCH_PROMPTS=mtbench40`, FastChat at
b494d0c6), sent one at a time after one warm-up request; temperature 0, seed
42, `max_tokens` 512, no `logprobs`, `cache_prompt` false. Thinking is left to
the chat template, which turns it on at effort "high". The estimand is the
decode rate over the first 512 generated tokens of each prompt, reasoning or
answer. Speculation does not preserve output at this commit (in the smoke
test the MTP text first differed from the baseline's at character 288), so
each arm's rate is
measured on its own text, and the ratio includes any effect of that text.

**Schedule.** One Williams square of six arms, baseline, baseline-b (the same
server again), and MTP depths 1 to 4: six blocks, each arm once per block,
carryover-balanced, row order shuffled with seed 20261206. 36 arm-runs, then
one retry of each that crashed, did not run, or whose acceptance collapsed,
each as its own run after the square. The client runs on vCPUs 8-10, the 1 s
GPU sampler and a 5 s host sampler (CPU and memory pressure, per-vCPU
counters) on vCPU 11. Nothing else runs on the host, as L3 decided. The session
that starts the run makes no tool call until it ends, and the driver refuses
to start unless its idle compaction is off. Xorg keeps its context on the card
and is recorded in `env.txt`. Driver `bench/run_a.sh`; report
`analysis/a_report.py`.

**What counts.** An arm-run counts when it did not crash, its server log names
commit a274a3948 and the target file, its shared libraries match those hashed
when the run started, its argv is the registered one, its server ran on vCPUs 0-7, it
answered all 40 prompts with tokens and decode time, a baseline drafted
nothing, and an MTP arm drafted with acceptance of at least 0.01. The first
attempt that counts is used; a retry joins its block although that block's
baselines ran earlier and its predecessor differs. A crash whose server the
kernel log names in an Xid 109 line (CTX SWITCH TIMEOUT, the code L3 saw, also
under other programs) is a host fault. Any other crash, including one with
Xid 13, 31 or 43, and a collapsed acceptance, is a failure of its depth. If an
MTP arm-run crashed and the kernel log could not be read, no verdict is
computed. A prompt is left out of every comparison if any counted
request for it generated fewer than 512 tokens or stopped for a reason other
than length. An arm with fewer than four counted blocks of six is not judged.

**Analysis.** Rate: `predicted_n / predicted_ms`, the server's decode
(prompt processing excluded; it counts the first token without its time, about
0.2 % above the server's own rate, the same for every arm). For arm a, prompt
p and block b, d(a, p, b) is the log rate minus the mean log rate of the
block's counted baselines for p. L(a, p) is its mean over blocks, D(a, b) its
mean over prompts. The estimate is the mean of L over prompts; its standard
error is the square root of var(L)/P + var(D)/B, with Welch-Satterthwaite
degrees of freedom. The first term carries the variation in text, the second
the timing offset each arm-run shares across its prompts; the per-request
residual enters both, so the error is conservative. The interval treats the 40
prompts as a sample of prompts like them.

- Noise floor: D(baseline-b, b) against baseline over the blocks, 90 %
  interval within +/-1 %. It shows that two identical servers agree within a
  block; it cannot detect a difference specific to the MTP arms. Text identity
  of the two baselines is described.
- Each depth against no speculation: a 98.75 % interval (Bonferroni over four
  depths); faster or slower when it excludes 1.
- Depth to use: among the judged depths with at most one failure, the one with
  the highest mean is the reference; a depth is near it unless the ratio of
  its rate to the reference's, computed the same way, has a one-sided 95 %
  upper bound below 0.98 (Bonferroni over the others), that is, unless it is
  shown more than 2 % slower. The chosen depth is the smallest near one.
  Smaller is preferred because it keeps less recurrent and draft state.
- Described; no decision rests on them: acceptance per depth and the step
  cost it implies,
  (1 + N x acceptance) / ratio; each depth's text against baseline (first
  differing character) and against itself across blocks; requests whose text
  repeats a 200-character span; the ratio without the prompts that reached
  their answer within 512 tokens; per category (five prompts each); per block;
  prompt-processing time and request wall time against no speculation; the
  spread of no-speculation rates across prompts; GPU temperature and clocks,
  steal, CPU and memory pressure per arm-run; every kernel Xid line, whatever
  its code.

No verdict is computed from a run that the driver did not finish
(`RUN_COMPLETE`), a pilot, a manifest (of the square or of a retry) that
differs from this text, one with more than four prompts left out, one with
fewer than four blocks holding both baselines, one where the noise floor
fails, or one where an MTP arm-run crashed and the kernel log could not be
read.

**Predictions.** `analysis/a_predictions.py` derives the ranges from
(1 + N x a(N)) / c(N): acceptance a(N) of 0.89, 0.68, 0.50 and 0.38 +/-0.05
(Unsloth's greedy figures for this model at depths 1 to 3, the fourth
extrapolated), and a step cost c(N) = k0 + k1 x N with k0 from 1.25 to 1.45
and k1 from 0.30 to 0.45, from about the 1.27 + 0.30 N that published RTX 4090
rates for this model at an older llama.cpp imply to higher. Sources are in the
script. The
ranges were written after the smoke test, whose first requests gave 1.232 at
depth 1; that number is not an input.

1. The noise floor holds.
2. Ratios to no speculation: depth 1 between 0.97 and 1.25, depth 2 between
   0.96 and 1.33, depth 3 between 0.84 and 1.23, depth 4 between 0.71 and 1.11.
3. Depth 1 or depth 2 is faster than no speculation.
4. Depth 4 is slower than depth 2: the 95 % interval of their ratio lies below
   1.
5. The chosen depth is 1 or 2. It fails if another depth is chosen or none is
   eligible.
6. Acceptance, accepted over drafted pooled over the kept prompts per depth, is
   above 0.80 at depth 1 and below 0.50 at depth 4, and falls at each step.
   With longest-prefix acceptance the fall is close to certain; the two bounds
   carry the prediction.
7. The implied step cost is between 1.55 and 1.90 at depth 1, and its
   least-squares slope over depths 1 to 4 is between 0.30 and 0.45: the range
   of c(N) above.

Predictions 2 and 4 are scored only for judged depths, 6 and 7 only when all
four depths are judged.

**Decision.** Later phases that measure speculative decoding use the chosen
depth if its lower bound against no speculation (98.75 %) is above 1.01;
otherwise the smallest near depth whose bound is; otherwise no speculation,
and the README says MTP did not speed up decode on this host under these
conditions. A depth not judged, or failed twice, is not used. If no verdicts
are computed, for any reason above, later phases run without speculation
until a registered rerun gives them. The choice is provisional until A2.
Phases run after A2 use the depth both decisions name (no speculation if both
name none), provided A and A2 ran the same build. If A and A2 differ, they use the
smallest depth that both show more than 1 % faster (lower bound above 1.01)
without two failures in either, otherwise no speculation; results from phases
run before A2 that used A's depth say so. If A2 gives no verdicts, A's choice
stands and is labelled unconfirmed. `analysis/a_report.py` given A2's and A's
directories prints this decision.

**Pilot.** After this text is pushed and before the run: one server without
speculation and one at depth 4, all 40 prompts once, then one without
speculation with `logprobs` on (`A_PILOT=1`). It checks that the identity
lines print at level 4, that depth 4 (the most memory) loads, how long an
arm-run takes, how many prompts reach their answer within 512 tokens, and what
`logprobs` cost. It may change only the log level, the identity check,
timeouts, and memory flags depth 4 needs to load, applied to every arm, each
by a dated addendum here; not the depths, prompts, gates, predictions or decision. A crash at
depth 4 in the pilot changes nothing. Its rates are disclosed with the results.

**A2.** The same design, build, driver, power limit and code, with seed
20261207 (`A_SEED=20261207`), run as its own session on another day and
reported beside Phase A, not pooled with it.

### Phase A revised before its run, after the pilot, 2026-12-05

The registration above was pushed at 14:23:12. The pilot ran from 14:23:32 to
14:32:06 (`results/pilot/a_20261205_142330`): baseline and depth 4 without
`logprobs`, then baseline with them, 40 prompts each.

What it showed:

- The identity lines print at `-lv 4`, depth 4 loads (20,299 MiB on the
  card at most), a server is ready in 12 to 14 s, and a complete arm-run's
  requests take about 2 to 2.5 minutes (124 s and 150 s).
- The baseline without `logprobs` aborted at its 27th prompt with a CUDA
  "unspecified launch failure"; the kernel logged Xid 109 against its server at
  14:25:42. Its 26 answered requests are kept.
- `logprobs` cost 9.6 % of the decode rate: over the 26 prompts both baseline
  runs answered, the rate with them was 0.9043 of the rate without (0.8968 to
  0.9158 per prompt), with identical text.
- Many responses end before 512 tokens: 10 of 26, 15 of 40 and 14 of 40
  requests stopped, and 20, 25 and 25 reached their answer within 512 tokens.
  Under the gate above, a prompt with any such request is left out, and more
  than four left out means no verdicts. As registered, the run would give
  none.

What was seen of rates: while reading why the pilot's first run failed, the
last 30 lines of `sq1.console`, which hold depth 4's requests from the 17th
prompt on and its aggregate, 135.6 tok/s. They show depth 4 accepting more and
running faster on the requests that stopped early (math, extraction) than on
those that ran to 512 tokens; over all 40, by a later count of depth 4's own
file, geometric means of 159.2 against 136.5 tok/s and acceptance 0.393
against 0.299 (15 and 25 requests). The baseline's console lines
and any depth-4 ratio to it were not read; the `logprobs` ratio above was
computed from the two baselines only. The session made no tool call from
14:23:35 until the pilot ended at 14:32:06; this revision was written after.

What changes, beyond what the pilot clause allowed, and why: the gate. A
request now counts if it ended by length or by stop and generated at least 32
tokens (fewer would give a rate from a handful of steps; the pilot's shortest
response was 83); a prompt is left out only if a counted request did not.
The alternative, keeping the first-512-token estimand and analysing only the
prompts that reach 512 tokens in every request, was rejected as the primary
analysis: that set is chosen by the response length, which speculation itself
changes, and in the pilot it would be about 25 prompts. It is kept as a
sensitivity analysis, with the same interval as the primary one. Since the
change admits the prompts on which depth 4 drafted best, a reader should
compare the two. Each arm's
rate is over the response it generated, up to 512 tokens. Since speculation
changes the text, an arm's response to a prompt may be longer or shorter than
the baseline's; the report describes, per depth, the ratio of generated
lengths to the baseline's and the number of prompts where they differ by more
than 5 %, and repeats the estimate over only the prompts where every request
reached 512 tokens. The estimand is now the decode rate over each response up
to 512 tokens, reasoning and answer. With responses of different lengths, the
rate `predicted_n / predicted_ms` is 1/(n - 1) above the server's own rate, not
a constant 0.2 %: in the pilot 0.008 % on average and at most 0.29 % on one
prompt. The sensitivity analysis without the prompts that reached their answer
now sits inside the 512-only one. Prediction 6's acceptance is pooled over the
kept prompts, which now include the stopped ones; in the pilot that moved
depth 4 from 0.299 to 0.319. Nothing else changes: the depths, prompts,
analysis, predictions and decision stand as registered.

### Phase A results, 2026-12-05

Run `results/a_20261205_144004`, 14:40:06 to 16:14:57, under the registration
as revised after the pilot. Report: `analysis/a_report_a_20261205_144004.md`.
The square's 36 arm-runs, then six retries; 33 of 36 cells counted. The
driver wrote `RUN_COMPLETE`, no prompt was left out, and the report gives
verdicts.

Every arm-run that failed ended with a CUDA "unspecified launch failure" after
an Xid 109 against its server, nine in all, six in the square and three in the
six retries: host faults under the registration, so no crash counted against a
depth. The counted retries are depths 1 and 4 in block 2 and depth 3 in block
5. The
three cells lost twice are depth 2 and depth 3 in block 0 and the baseline in
block 5, so depths 2 and 3 and the noise floor rest on five blocks, the other
depths on six, and every comparison in block 5 rests on baseline-b alone.

| depth | ratio to no speculation | 98.75 % interval | acceptance | implied step cost |
|---|---|---|---|---|
| 1 | 1.3058 | 1.2780 to 1.3341 | 0.798 | 1.38 |
| 2 | 1.3536 | 1.2998 to 1.4096 | 0.581 | 1.60 |
| 3 | 1.2520 | 1.1918 to 1.3152 | 0.427 | 1.82 |
| 4 | 1.1366 | 1.0770 to 1.1994 | 0.319 | 2.00 |

| prediction | result |
|---|---|
| 1. the two baselines within +/-1 % | holds: 0.9999, 0.9972 to 1.0025 over five blocks |
| 2. ratios in the predicted ranges | fails at every depth: each point estimate is above its range's upper end (1.25, 1.33, 1.23, 1.11) by 4.5, 1.8, 1.8 and 2.4 %; only depth 1's interval lies wholly above its range |
| 3. depth 1 or 2 faster than no speculation | holds: all four depths are faster |
| 4. depth 4 below depth 2 | holds: their ratio's 95 % interval ends at 0.8516 |
| 5. the chosen depth is 1 or 2 | holds: depth 1 |
| 6. acceptance above 0.80 at depth 1, below 0.50 at depth 4, falling | fails: 0.798 at depth 1; the other two parts hold |
| 7. step cost 1.55 to 1.90 at depth 1, slope 0.30 to 0.45 | fails: 1.38, slope 0.210 |

The decision registered before the run: depth 2 has the highest mean; depth 1
runs at 0.9646 of it, with a one-sided upper bound of 0.9830, so it is not
shown more than 2 % slower and is near; depths 3 and 4 are shown more than 2 %
slower. The chosen depth is 1, whose lower bound against no speculation,
1.2780, is above 1.01. Later phases that measure speculative decoding use MTP
at depth 1, provisional until A2.

The margin is narrow: depth 1's bound is 0.9830 against the 0.98 threshold
(these figures and most of the ones below that `a_report.py` does not print
come from `analysis/a_extra.py`; the text differences of mt113, mt132 and mt133
and mt85's repetition in all six blocks were read from the responses with
`a_report.py`'s loader and are not printed by either script).
Leaving out one prompt at a time, two of the 40 removals would show depth 1
more than 2 % slower and choose depth 2: mt81_writing (bound 0.9792) and
mt85_writing (0.9796), the prompt on which depth 1's text repeats (below). No
other single prompt changes the choice. Over the 24 prompts that ran to 512
tokens, depth 1 stays near (0.9837, bound 1.0094). The registered choice
stands; A2 tests it.

What this shows and what it does not:

- **MTP speeds decoding on these prompts by about a third at depths 1 and
  2**, each arm on its own, different text. Every depth is faster than no
  speculation; depth 2 by 35.4 %, depth 1 by 30.6 %, falling to 13.7 % at
  depth 4. Within the session the estimates are
  precise: each depth's ratio per block varies by under 1 % (0.4 to 0.9 %). The intervals
  are wider because the gain differs between prompts.
- **The ratios were above their predicted ranges while acceptance was below
  its assumed values** (0.798 against 0.89 at depth 1, 0.319 against 0.38 at
  depth 4). The step cost implied by the two, (1 + depth x acceptance) over the
  ratio, is derived, not measured: 1.38 plain decode steps at depth 1, rising
  about 0.21 per depth, below the registered 1.55 to 1.90 and 0.30 to 0.45,
  which started from what RTX 4090 rates at an older llama.cpp imply. It
  combines drafting, verification and state rollback, which this design does
  not separate, and the difference from the 4090 figures cannot be put on the
  card rather than the build, the prompts, thinking, or the clock offsets this
  card ran with (erratum below).
- **The chosen depth is not the fastest one.** The rule prefers the smallest
  depth not shown more than 2 % slower than the fastest; depth 1 gives up an
  estimated 3.5 % against depth 2. That was registered for depth 1's smaller
  state and is a choice, not a finding.
- **The gain depends on the prompt.** Per category (five prompts each, not
  judged) it is largest on math and extraction (1.395 and 1.514 at depths 1
  and 2 for math) and smallest on humanities, roleplay and writing, where depth
  4 is 1.000 to 1.023. Over only the 24 prompts where every request reached 512
  tokens, the ratios are lower: 1.2729 (1.2410 to 1.3057) at depth 1 and
  1.2938 (1.2307 to 1.3602) at depth 2; the order of the depths is the same.
  The revision after the pilot admitted the prompts that stop early, and they
  gain more, as the pilot's depth-4 lines had shown.
- **Per token, whole requests gain less than decode.** Request wall time per
  generated token, which adds prompt processing and HTTP, is 0.781 of no
  speculation's at depth 1 and 0.753 at depth 2 (1.28 and 1.33 times as fast,
  against 1.31 and 1.35 for decode). Per request it is 0.760 and 0.738,
  because MTP's responses are also shorter. Prompt processing takes 1.09 to
  1.10 times as long with MTP; the server runs the MTP head over the prompt's
  batch too (`common_speculative_process`, `tools/server/server-context.cpp`),
  which would explain it, but that was not measured separately.
- **The text changes, and the ratio includes what that does.** MTP's text
  equals the baseline's in 10 to 16 of 160 to 200 requests per depth; the
  median first difference is at character 154 to 185. Responses are 1.3 to
  2.7 % shorter on average, and 7 to 10 of 40 prompts have a length ratio
  outside 0.952 to 1.050. At depth 1, prompt mt85_writing repeats a
  200-character span in all six blocks; neither the baseline's text nor any
  other depth's does. Against no speculation it does not raise depth 1's ratio
  (1.21, 38th of 40), but against depth 2 it is the second most favourable
  prompt for depth 1 (1.077), which is why it bears on the choice above.
  Text is not fully reproducible without speculation either: across blocks
  the baseline gave a different text for 2 of 40 prompts (mt113_math in one
  block, mt132_extraction in another), and depth 1 for one (mt133_extraction).
- **Absolute rates are for this server, these prompts and this card's
  clocks.** Without speculation, requests ran at 125.3 to 129.3 tok/s, mean
  127.3; this is llama-server's decode over responses of up to 512 tokens, not
  llama-bench's tg128 (134.13 in L2). Thinking ran at the template's effort
  "high"; 13 prompts reached no answer within 512 tokens in any request, so for
  them the rate is over reasoning alone.
- **The host faulted often.** Nine Xid 109 aborts in 95 minutes, against two
  in L3's 92 minutes and one in the pilot's nine. They came at four prompts:
  four at mt134_extraction under four arms (depths 1, 3 and 4 and the
  baseline), two at mt124_coding, two at mt105_reasoning and one at
  mt131_extraction. Each arm-run sends the prompts in the same order, so the
  prompt and the time into the arm-run are not separated. Their cause is not
  known; the Xorg that holds a context on the card runs to apply the clock
  offsets (erratum below). A retried arm-run ran after the square, with other
  neighbours and baselines from earlier, as registered.
- **Activity on the host.** The session that started the run made no tool call
  from 14:40:08 until the run ended; it had idle compaction off. Two other
  Claude Code processes wrote files during the run: the idle session in
  another directory appended session metadata to its transcript at 15:56:01,
  inside block 5's baseline first attempt, and one of the two rewrote
  `~/.claude/remote-settings.json` at 15:47:26, inside depth 3's first attempt
  in block 5. Both arm-runs aborted (Xid 109 at 15:56:44 and 15:48:22) and are
  not counted; that both writes fell in aborted arm-runs is described, not
  tested. The VS Code server's agent host, resident since October, ran its
  update check at 16:12:52, inside depth 3's counted retry in block 5, whose
  ratio is not an outlier (1.2545). The system journal holds only the driver's
  and the runner's sudo entries and the nine Xid lines.
- **One session.** The intervals describe prompts like these in this session.
  A2, the same design with another seed on another day, is registered and has
  not run.

### Erratum: the card ran with clock offsets in every phase, 2026-12-05

Found while reviewing the Phase A results. A systemd service on this host,
`gpu-overclock.service`, enabled and running since the boot of 2026-10-14
18:41, starts a headless Xorg (the process that holds a context on the card),
sets the power limit to 450 W, and applies
`GPUGraphicsClockOffsetAllPerformanceLevels` +100 (MHz, graphics) and
`GPUMemoryTransferRateOffsetAllPerformanceLevels` +800 (MT/s, which
nvidia-smi shows as +400 MHz of memory clock) through `nvidia-settings`
(`/usr/local/bin/gpu-apply-offsets.sh`, `/var/log/gpu-oc-apply.log` written at
18:41:30). Read back on 2026-12-05: both offsets in force, fan control
automatic. The power limit was set back to 420 W for these phases
(`HOST_CHANGES.log`); the offsets were not touched and are still applied. The
card's maximum clocks read 2,220 MHz graphics and 10,151 MHz memory, against
2,130 and 9,751 at stock.

This was known on this host before. The qwen3.8 repository found the same
offsets on 2026-08-24 (`docs/GPU_AS_FOUND.md`), aborted a run over them, reset
them and checked for them in every later run (the boot of 2026-08-23 had
applied them); the service stayed enabled, and the boot of 2026-10-14 applied
them again. This repository's runner compares only the power limit with its
default as a sign of overclocking, which the offsets do not touch. The data
showed the offsets from the start and nothing read them: L1's `env.txt`
recorded the 2,220 and 10,151 MHz maxima; L1's and L2's snapshots around each
invocation read the memory clock at 10,151 or 9,901 MHz, each 400 above
stock's value for its performance state, apart from the first of each phase,
taken with the card idle at 405 MHz (the snapshots record the state only from
Phase A on, the 1 s sampler throughout); and Phase A's snapshots recorded the
2,220 and 10,151 maxima in every arm-run, and 9,901 MHz in all 42 taken in P2
at the end of an arm-run. L3 recorded the power limit and the SM clock only;
that it ran with the offsets follows from L2 before it and Phase A after it.
The README's host section and every phase above described the card as at its
default without saying so about the clocks.

Every phase here ran overclocked, by about 4 % on both clocks (the +100
graphics offset raised the maximum by 90 MHz). Nothing was varied by it, so
what it can change is the size of the numbers, not which condition was
measured. What it does to each result (`analysis/a_extra.py`, output in
`analysis/a_extra_a_20261205_144004.md`, for the Phase A figures):

- **Absolute rates** (L1's tg128 109.67, L2's 134.13 and 4,774.75, Phase A's
  127.3 without speculation) are those of this card with the offsets. At stock
  they would be lower by at most about the offset in the clock the workload
  depends on, a few per cent; this repository has not measured by how much.
  They should not be set beside figures from cards at stock clocks.
- **L1's power-limit block** describes the card with the offsets: an offset
  moves the clock reached under each power cap. **L1's depth and K/V block**
  compares different GPU kernels, so its conditions may respond to the offsets
  differently, as Phase A's arms may (below). Its two verdicts on retention at
  131072 tokens lie 5.9 % and 13.8 % inside their bounds, more than an effect
  of a few per cent could move; its verdict that q8_0 is below depth 0 at
  every depth rests on 16384's 0.977, 2.3 % inside, which such an effect
  could. In the power-limit block, the second part of P4 rests on 0.849
  against 0.853, 0.5 % apart, which it could reverse. The other blocks compare
  conditions within one setting.
- **L2 and L3** compare conditions that differ on the CPU side (how the n-gram
  table is read, other work on the host) under the same offsets. The GPU's
  time per step is the same in every condition, but its share of the step is
  not, so an offset moves a ratio by about its own size times the difference
  in that share. In L3 the shares differ little. In L2 they differ more; no L2
  prediction rests on pp512, prediction 3, which compares conditions in tg128,
  holds at 1.182, far beyond a few per cent, and prediction 1 compares spreads
  within a condition, which a fixed offset barely moves. Their conclusions do
  not depend on the offsets.
- **Phase A** compares arms that may respond to the two clocks differently. On
  this host, for a dense Qwen3.8-27B, the qwen3.8 repository measured decode
  without speculation responding to the memory clock with an elasticity of
  0.79 to 0.81 and to the SM clock with 0.27 to 0.30, and its MTP arms at
  depths 3 and 7 with 0.13 to 0.18 and 0.76 to 0.83, the SM figures between
  1,200 and 1,710 MHz (`docs/RESOURCE_RESPONSE.md`,
  `analysis/phase_r2_elasticity.txt`). Under load here the memory clock is
  9,901 MHz with the offset against 9,501 at stock, which is the interval
  qwen3.8 measured, and the SM clock's median is 2,010 MHz against about
  1,920, above the range it measured. Transported, the memory offset would
  lower the speculative-to-plain ratio by 2.5 to 2.8 % and the core offset
  raise it by 2.1 to 2.6 %: together between -0.7 and 0.0 %. That is an
  estimate from another model, other depths and a lower clock range;
  Qwen4-35B-A3B activates far fewer weights per token and gathers its n-gram
  rows on the CPU, so its elasticities may differ. Taken as a bound of about 3
  % on each depth's ratio: every depth stays faster than no speculation (the
  lowest bound is 1.077). The order of the depths stays if they shift
  together; if each shifted independently by 3 %, depths 1 and 2 (3.7 % apart)
  or 1 and 3 (4.3 %) could swap. The choice between depths 1 and 2 is within
  0.31 % of its threshold. In qwen3.8 the deeper arm (depth 7) responded more
  to the SM clock than the shallower (depth 3); on the memory clock the two
  did not differ consistently. The same transport puts the deeper arm up to
  about 0.4 % ahead under the offsets. If that direction holds for depths 2
  and 1 here, the offsets favour depth 2, and at stock clocks depth 1 would be
  further from the threshold, its choice unchanged; only the opposite
  direction, which has not been measured for these depths, could change it.
  Prediction 2's failure stands at depth 1 (4.5 % above its range) but at
  depths 2 to 4 (1.8 to 2.4 % above) could go either way. Prediction 7's
  failure stands: with each depth's ratio moved 3 % either way independently,
  the step cost at depth 1 is 1.34 to 1.42 against a floor of 1.55, and the
  slope 0.170 to 0.251 against 0.30.
- **The Xid 109 aborts** (two in L3, one in the pilot, nine in Phase A) all
  happened with the offsets applied and the service's Xorg holding a context.
  Either could be involved; nothing here tests which.

What follows: the offsets stay for now (they are not to be changed on this
host at present). Every later phase, A2 included, records the clock state
(`bench/gpu_state.sh`: both offsets, fan control, maximum clocks, power limit)
before it runs, names it in its results, and refuses to run in any other state
(fan control automatic was read back on 2026-12-05, not recorded during the
earlier phases), so that its results are comparable with these. Measuring the
effect of the offsets would take a run at stock clocks, registered as its own
phase when the host can be changed.

### Phase A, more description after the results, 2026-12-05

Written after the results, from the same run, without the GPU:
`analysis/a_more.py`, output in `analysis/a_more_a_20261205_144004.md`. It was
prompted by the qwen3.8 repository's finding that on this host its speculative
arms decoded at a 2 to 4 % lower clock than its baseline.

- **The SM clock hardly differs between arms.** Inside each request's decode
  window, every arm's median SM clock was 2,010 MHz; each depth's mean clock
  against its block's baselines differs by 0.08 % or less averaged over
  blocks, and by -0.49 to +0.91 % in single blocks. The speculative arms drew
  0.8 to 9.5 % more power, and at depth 4 the power-cap bit was set in 0.211
  of the samples against 0.030 and 0.039 for the baselines, while depth 4's
  mean clock was 0.04 % below theirs. A difference in SM clock can therefore
  move the ratios above by under 0.1 % averaged over blocks and under 1 % in
  any block. The memory clock was not sampled during decoding, only at the end
  of each arm-run. This says nothing about the elasticities the erratum
  transports.
- **The step cost is now counted.** The server logs record each request's
  verification steps. Leaving out each response's first token, which comes
  from the prompt's batch, steps produced 1.80, 2.16, 2.28 and 2.28 tokens at
  depths 1 to 4; all tokens per step over the decode-rate ratio gives 1.380,
  1.600, 1.825 and 2.006, the values the results derived, within 0.01.
  Measured directly per request, a step took 1.394 times a plain token at
  depth 1, rising 0.226 per depth. Prediction 7 fails either way.
- **About half of the slope is inside the drafting timer.** The server's own
  timer around the draft call, which runs on the host and waits for the
  draft's tokens, puts drafting at 0.120 of a plain token per step at depth 1
  and 0.102 more per depth; the rest of the 0.21 is verification, rollback,
  the draft head's pass over the verified tokens and the remainder. The timer
  includes the draft's GPU time, since sampling each draft token synchronises
  with the device; it can also include the end of the draft head's pass over
  the verified tokens, which the server submits without waiting and no timer
  of its own covers. The target's decode is waited for before it.
- **Depth 4 gains nothing per step over depth 3.** Its steps produced 2.2750
  tokens against 2.2800; the fourth draft position was accepted in 0.021 of
  steps. Depth 4's lower ratio comes almost entirely from its higher step
  cost.
- **Position in the arm-run.** The prompts run in one fixed order, so this is
  a fit across prompts, not a change over time: in both baselines the fitted
  line falls about 0.5 % from the first position to the last (0.48 and 0.56
  %). With a fixed effect per category the estimate is too imprecise to say
  anything (baseline: -0.042 % per position, -0.104 to +0.020 %). Position,
  category and time within an arm-run cannot be separated in this design.
- **The baselines' text.** baseline-b gave the same text in all six of its
  blocks for every prompt; baseline gave a different text in one block each
  for mt113_math (from character 434) and mt132_extraction (from 284).

### Phase A2 results, 2026-12-06

Run `results/a2_20261206_172812`, 17:28:12 to 19:06:28, under Phase A's
registration as revised after its pilot, seed 20261207, from harness commit
142a413. Its manifest and Phase A's record the same llama-server binary and
libraries, target file, prompt set and runner (sha256 dddc9c93...), and the
clock offsets were checked by `bench/gpu_state.sh --expect`. Report:
`analysis/a_report_a2_20261206_172812.md`; its first note, that the runner is
not byte-identical to the one in this tree, refers to the Phase D harness
(f39f27c to 3da5829), which changed the runner on a branch that harness commit
142a413 does not contain; A2 ran Phase A's runner (sha256 dddc9c93..., as
committed in 671d157).

33 of 36 cells counted. 11 of the 44 arm-runs crashed, two of them baselines,
each with an Xid 109 against its server, a host fault under the registration
(`analysis/crash_summary_20261207.md`). Depth 2 rests on five blocks and depth
4 on four; the others on six.

| depth | decode-rate ratio to no speculation, Phase A | A2 | A2's 98.75 % interval |
|---|---|---|---|
| 1 | 1.3058 | 1.3050 | 1.2774 to 1.3332 |
| 2 | 1.3536 | 1.3535 | 1.2992 to 1.4100 |
| 3 | 1.2520 | 1.2512 | 1.1908 to 1.3147 |
| 4 | 1.1366 | 1.1357 | 1.0762 to 1.1985 |

Every depth's ratio is within 0.001 of Phase A's, and acceptance is Phase A's
to three decimals (0.798, 0.581, 0.427, 0.319). The predictions come out as in
Phase A: 1, 3, 4 and 5 hold, 2, 6 and 7 fail. The registered rule names depth
1 again, by as narrow a margin: its one-sided upper bound against depth 2 is
0.9836 (Phase A 0.9830), against the 0.98 threshold. A and A2 ran the same
build, so later phases use depth 1, no longer provisionally. Two sessions are
too few to estimate the spread between sessions. Two shell loops calling
`pgrep` ran on the host during A2, which the registration did not allow; see
the erratum after Phase D's results.

## Phase B: decode and prompt processing by context depth and K/V cache type

Registered 2026-12-05, after Phase A and before any Phase B data. A review of
a first draft changed it before this text; what it found is listed below.

**Question.** How llama-bench's decode (tg128) and prompt processing (pp512)
change with the context already in the cache, from 0 to 131,072 tokens, with
the K/V cache in q8_0 or f16, and which type a later phase without
speculation should use at long context.

L1 asked this and could not answer it: its table was mapped with
`--lazy-mode off`, the page cache was evicted unevenly between invocations,
invocations with identical arguments differed by 8.2 % in tg128, and with f16
tg128 was higher at 16384 to 65536 tokens than at none, which depth cannot
cause. L2 showed that copying the table into process memory removes that.
The card runs with the clock offsets the erratum above describes; the driver
refuses to start in any other clock state.

**What depth and K/V type mean here.** llama-bench fills the cache to depth D
once per invocation, untimed, keeps a copy, and restores it before each timed
repetition (`tools/llama-bench/llama-bench.cpp`); pp512 at D is the rate of
512 new tokens after D cached ones, tg128 the rate of 128 single-token decode
steps after them. Only some of Qwen4's layers keep K/V, and its attention
selects a bounded set of cached tokens per query. At this commit, on sm_86, a
single-token query on a quantized cache takes the vector kernel
(`ggml/src/ggml-cuda/fattn.cu`, kernel selection), which reads every cell,
while f16 can take the MMA kernel with sparse gathering; the f16-against-q8_0
contrast at depth is therefore mostly one between two kernel paths, not
between two precisions. At depth 0 they differ too: on sm_86 f16 takes the
dense MMA kernel rather than the vector one, and q8_0 turns on a Hadamard
rotation in this model. `-ctk` also sets the type of the cache the attention's
indexer reads in full at every step. The sparse gather applies once the cached
length passes about 4,096 cells, so at every depth above 0 here. All of this concerns decode one
token at a time: a speculative step verifies several tokens, which can take
another path, so this phase says nothing about K/V under speculation.

**Conditions.** K/V cache q8_0 or f16 (`-ctk` and `-ctv` together) at depth 0,
16384, 32768, 65536 and 131072: ten conditions. Every invocation:
`llama-bench -ngl 999 -fa on -ot per_layer_token_embd=CPU -ctk X -ctv X -d D
-p 512 -n 128 -r 5 -t 8 -lm none -lzm off -o jsonl`, pinned with `taskset -c
0-7`, the 1 s sampler on vCPU 11, nothing else on the host. Six rounds, each a
random order of the ten, seed 20261208, written to `schedule.tsv` first. The
run starts with the GPU at 50 °C or less, taken as its reference. Each
invocation starts once the GPU is back within 10 °C of the reference, at
least 10 s and at most 90 s after the last, and its starting temperature is
recorded; deep invocations heat the card, the random order spreads that over
conditions, and the wait limits how much reaches the next. An invocation
whose llama-bench exits other than 0, writes other than two rows, or loses the
sampler is run again once at the end of its round. An invocation counts when
it did none of those and its two rows' fields match the condition (depth, both
cache types, 8 threads, load and lazy modes, commit); a field mismatch is left
out by the report, not rerun, since a rerun would repeat it. The last counted
attempt in a round is used. The command has not run at a depth above 0 with
the table copied; the copy and a 131,072-token f16 state take about 15 GiB of
host memory, against about 25 GiB available. Driver `bench/run_b.sh`; report
`analysis/b_report.py`.

**Analysis.** Every comparison is within a round, then over rounds: the mean
log ratio and its t-interval. If any comparison has fewer than four rounds in
which both of its conditions counted, no verdict is computed.

- Retention: each depth against depth 0 of the same K/V type, 95 %. It
  includes whatever clock state the fill leaves behind; the GPU's SM clock,
  temperature and power over the samples with the GPU at least half busy, and
  each invocation's starting temperature, are described.
- K/V type: f16 against q8_0 at the same depth, 95 %, and 98.75 % (Bonferroni
  over the four depths above 0) for the decision; at depth 0 a 90 % interval
  against +/-1 %, the bound L3 settled on for tg128.
- pp512 is reported the same way, with the median repetition beside the mean
  (L3 found occasional slow pp512 repetitions); it is described, and tg128
  carries the predictions and the decision.

No verdict is computed for a run the driver did not finish (`RUN_COMPLETE`),
a dry run, fewer than six rounds scheduled, a scheduled invocation that never
ran, a failed first attempt not run again, an interrupted one, or any
comparison short of four rounds.

**Predictions.** L1's depth block, for all its confounds, kept 0.571 of tg128
at 131072 with q8_0 and 0.897 with f16; an RTX 5090 Laptop on llama.cpp master
with this quant kept 0.48 and 0.82 (llama.cpp #33682, which traces the q8_0
loss to the masked attention path this build still uses). The kernel paths
above say the same: q8_0's decode reads every cached cell, so its step time
grows with depth, and f16's gathers a bounded set, so it grows less.
Predictions 1 and 4 are judged on point estimates.

1. At 131072, q8_0 keeps between 0.40 and 0.70 of its depth-0 tg128, and f16
   between 0.75 and 1.00.
2. f16 is faster than q8_0 in tg128 at every depth above 0 (98.75 % lower
   bound above 1).
3. At depth 0, f16 and q8_0 are within +/-1 % of each other in tg128. No
   decision rests on it.
4. q8_0's tg128 retention falls at each step of depth.

**Decision.** For later phases without speculation: D* is the smallest depth
above 0 such that, at it and every measured depth above it, f16 is shown more
than 1 % faster than q8_0 in tg128 (98.75 % lower bound above 1.01). A phase
whose requests reach a depth of at least D* (its longest prompt plus its
generation, not the `-c` it allocates) uses f16 K/V; otherwise q8_0, as every
phase so far. Beyond 131,072 tokens this is an extrapolation. If no such depth exists, or no verdicts are computed, q8_0. If
f16 at the phase's context does not fit beside the other weights, q8_0, and
the phase says so. Phases with speculation decide their K/V type separately.

**What the review of the first draft changed.** The decision applied a
single-token result to every later phase, including speculative ones, and did
not say how a phase's context maps to the measured depths; it now covers
phases without speculation and uses a threshold depth. The four-round rule
counted rounds per condition, so a comparison could rest on two; it now counts
rounds per comparison. A fixed 10 s gap let a deep invocation's heat reach
the next; invocations now wait for the GPU to cool and the clocks are
described; a second review set the wait at 10 °C and 90 s, since 3 °C above
an idle reference would have added about two and a half hours. The equivalence
bound at depth 0 was +/-2 %, which L3 had rejected
for tg128; it is +/-1 %. The report now checks each row's fields against its
condition, does not crash on a truncated row or a run that never started,
refuses a failed first attempt that was not retried, and describes the
median pp512 repetition. The dry run records the real command line.

### Phase B results, 2026-12-05

Run `results/b_20261205_191636`, 19:16:38 to 20:23:51, under the registration
above. Report: `analysis/b_report_b_20261205_191636.md`; the numbers below
that it does not print come from `analysis/b_extra.py`, in
`analysis/b_extra_b_20261205_191636.md`, written after the run ended. All 60
scheduled invocations ran, the driver wrote `RUN_COMPLETE`, every condition
counted in all six rounds, and the report gives verdicts. This session made no
tool calls between the run's start and `RUN_COMPLETE`, but the host's journal
shows one interactive SSH login by its user from another machine, from
19:40:44 to 19:40:51. It overlaps the end of invocation 24 (q8_0 at 131072,
round 3, 19:39:45 to 19:40:48), about the last two of its tg128 repetitions:
64.63 and 64.61 tok/s against 64.82, 64.83 and 64.74 before them
(`024_r3_p3_d131072_q8_0_a1.jsonl`), while the condition's 30 tg128
repetitions over all rounds ranged from 64.61 to 64.86.

Three first attempts failed and each counted when run again at the end of its
round. Each ended in a different CUDA error caught in a different place; two
came with kernel lines this host had not logged since it booted on
2026-10-14:

| attempt | CUDA error | caught in | Xid |
|---|---|---|---|
| round 2, q8_0 at 32768 | unspecified launch failure | `launch_mul_mat_q` | 109 |
| round 3, q8_0 at 32768 | misaligned address | `ggml_backend_cuda_synchronize` | 13, 31 (MMU fault) |
| round 4, f16 at 65536 | illegal memory access | `ggml_cuda_compute_forward` | 13 (out-of-range address), 13, 43 |

Before this run the kernel log of this boot held only Xid 109, and the part
of the boot before it that the journal keeps, from 2026-09-23, none
(`analysis/xid_by_boot_2026-12-05.txt`). The two later
attempts ended before their condition's counted attempts began their timed
repetitions, so during loading or the untimed fill; the first ended a few
seconds after that point, through a context-switch timeout, so where it hung
is not known. q8_0 at 32768 failed in two consecutive rounds, 2 of its 8
attempts. This run cannot say whether the faults come from this build at long
context or from the card's clock offsets: both were present in every
invocation, and the same arguments ran cleanly when repeated. Both types
failed, so the decision does not rest on them; a later phase that fills long
contexts should expect them and keep a rerun rule.

tg128, retention against depth 0 of the same type (95 % intervals are all
within 0.003 of the point estimate):

| depth | q8_0 | f16 | f16 against q8_0 | 98.75 % interval |
|---|---|---|---|---|
| 0 | 1 (134.0 tok/s) | 1 (135.3 tok/s) | 1.0096 | 1.0046 to 1.0147 |
| 16384 | 0.8730 | 0.9409 | 1.0882 | 1.0868 to 1.0895 |
| 32768 | 0.7861 | 0.9187 | 1.1799 | 1.1777 to 1.1821 |
| 65536 | 0.6498 | 0.8735 | 1.3573 | 1.3535 to 1.3610 |
| 131072 | 0.4832 | 0.8032 | 1.6784 | 1.6742 to 1.6826 |

| prediction | result |
|---|---|
| 1. retention at 131072: q8_0 0.40 to 0.70, f16 0.75 to 1.00 | holds: 0.4832 and 0.8032 |
| 2. f16 faster than q8_0 at every depth above 0 | holds: the lowest 98.75 % bound is 1.0868, at 16384 |
| 3. at depth 0, within +/-1 % | fails: f16 is 0.96 % faster, but the 90 % interval, 1.0070 to 1.0123, reaches past +1 %. No decision rests on it |
| 4. q8_0's retention falls at each step | holds |

The decision registered before the run: f16 is shown more than 1 % faster than
q8_0 at 16384 and every depth above it, so D* is 16384. A later phase without
speculation whose requests reach a depth of 16384 tokens or more uses f16 K/V;
below that, q8_0. Phases with speculation decide separately. f16 was not
slower than q8_0 at any depth, depth 0 included (98.75 % lower bound 1.0046),
so below D* q8_0 is kept for its smaller cache and for continuity with the
earlier phases, not for speed. f16 at 131072 peaked at 22,887 MiB of the
24,123 that CUDA reports (`env.txt`), against 21,415 for q8_0, in samples
taken once a second, so a phase that adds anything on the card at that depth
may not fit, and the registered rule then keeps q8_0.

This holds for this build. The gap between the types grows with depth, as a
q8_0 decode that reads every cached cell and an f16 decode that gathers a
bounded set would make it; the run is consistent with that account and does
not test it. An open llama.cpp pull request, #33682, gives a q8_0 cache the
sparse kernel and reports q8_0 close to f16 with it; after it, this comparison
would need measuring again. Earlier versions of its description, on
2026-12-04, gave decode rates on an RTX 5090 Laptop with IQ4_XS, from the PR's
own build with its change turned off, whose ratios at 131072 to depth 0 are
0.48 for q8_0 and 0.82 for f16, close to these; the registration called that
build llama.cpp master. The current version no longer has them. L1's
confounded 0.571 and 0.897 were both higher.

The clocks while each condition ran (`b_extra`): over a whole invocation the
SM clock's median fell from about 2,040 MHz at depth 0 to 1,935 at 131072 for
both types, but at depth most of an invocation is the untimed fill. Over tg128
alone, f16's median SM clock was 2,040 MHz at every depth, at 294 W at 131072
with the power cap never active, while q8_0 ran under the power cap in every
sample at 65536 and 131072, at 2,002 and 1,935 MHz. So q8_0's retention at
those depths includes a clock about 2 and 5 % lower than at depth 0, f16's
does not, and the type comparison there includes the same difference. At 16384
and 32768 both types decoded at 2,040 MHz, so D* does not depend on it. How
the power cap would bind at stock clocks was not measured.

Described, not registered:

- pp512 kept 0.82 of its depth-0 rate at 16384 with either type and 0.84 at
  32768: in every round the shallower depth was slower. Nothing here explains
  it. f16 against q8_0 in pp512 ranged from 0.98 to 1.03; the 0.98, at 65536,
  is 1.006 without the first round (next item).
- The run's first invocation, q8_0 at 65536, started at 42 °C, the others of
  its condition at 52 °C. Its pp512 was 15.3 % above the other five rounds'
  mean and its tg128 0.3 %. Its SM clock was 1.9 to 2.7 % higher, too little
  to account for 15 %; the cause is not known. It widens q8_0's pp512
  retention interval at 65536 (0.7278 to 0.8221) and does not touch tg128.
- 10 of 300 pp512 repetitions fell 12 to 16 % below their invocation's
  median, nine of them at 65536 and 131072, like the slow repetitions L3
  found.
- No wait between invocations reached the 90 s limit (median 26 s); every
  invocation after the first started at 52 °C or less.

## Phase D: qwen3.6's speculation conditions, run on Qwen4

Registered 2026-12-05 and 2026-12-06, after Phases A and B and before D1, D2
or D3 ran. The text was revised several times after the harness's smoke tests
had started, one of which crashed; that history, and what it could have
influenced, is at the end of this section.

**Question.** The qwen3.6 repository measured speculative decoding on
Qwen3.6-35B-A3B on an RTX 3090 at llama.cpp 3737e4137 and found it slower than
none under some conditions. Phase A found MTP at depths 1 to 4 faster than none
on Qwen4-35B-A3B. This phase runs those conditions on Qwen4, with this build,
on this host, and says for each whether speculation is slower than none here.
Every condition is compared with no speculation in the same blocks of the same
invocation. Only the direction is set beside qwen3.6's result: the host, build,
quantisation, prompts, token cap and measure all differ.

What qwen3.6 measured, and where (its `v4_audit_2026_08_25/README.md` and its
top-level `ERRATA.md`):

| condition | qwen3.6 run, measure | qwen3.6 result | shown slower there? |
|---|---|---|---|
| `ngram-cache` | O2, pooled decode rate, 9 blocks | -19.0 %; -32.6 and -40.0 % in two other runs | yes |
| `ngram-mod`, lookup 24, drafts 48 to 64 | O2, pooled | -10.9 % (-11.4 to -10.5) | yes |
| `ngram-map-k4v`, drafts of 8 | O2, pooled | -0.3 % (-0.6 to 0.0); 216 draft tokens over 27,000 generated | no |
| external draft model (Qwen3.5-0.8B, Q4_K_M, BOS override) | O2 depths 1 and 8, run C depth 4, pooled | -74.8, -73.3, -71.1 % | yes |
| MTP depth 8, thinking on | M1, aggregate including prompt processing, 3 repeats | -30.9 %; not measured again | yes, once |
| MTP depth 4, thinking off | M3, pooled, free stop | -8.2 %; -0.3 % on the prompts whose lengths matched (A17) | not after matching length |
| MTP depth 2 with requests in flight | M2, aggregate, 3 repeats per level, each level its own invocation; one in flight from M1 | +18.6 % at 1, +3.4 % at 4 (repeats +0.5, +8.0, +1.9), -7.6 % at 8 (-15.0, +0.1, -7.0) | at 8 only, in two of three repeats |

These runs used 10 prompts and a 300-token cap, with thinking on except in
qwen3.6's runs M3 and D. Here each condition comes out slower than no
speculation, faster, or not shown either way, unless its arm is not judged,
failing or crashing under the rules below. Where qwen3.6 showed it slower,
slower here is the same direction and faster the opposite; where it did not,
the result is reported without a comparison. The thinking-off row is filled
from both of D2's depth-4 arms, and the in-flight row from depth 2 at 1, 4 and
8 and depth 1 at 8. For requests in flight, the direction is set beside
qwen3.6's only for MTP depth 2 at eight in flight, the one level where qwen3.6
showed a loss.

**What this build does.** At a274a3948, on qwen4exp, the n-gram types and an
external draft model do not get the recurrent-state replay the MTP arms use
(`need_n_rs_seq`, `common/common.h:418-429`). When their draft is checked, the
server saves the recurrent state, restores it on a rejection and replays
(`tools/server/server-context.cpp`). For MTP the replay buffer grows with
depth.

On sm_86 the expert matmuls (IQ4_XS and Q4_K) use the MMVQ kernel up to 8
columns and a few-row MMQ kernel from 9 (`ggml/src/ggml-cuda/mmq-few.cu`,
`mmvq.cu`). An MTP step at depth N verifies N + 1 tokens, so depth 7 is the
last depth inside MMVQ for the expert matmuls and depth 8 the first past it.
The other quantised matrices whose rows hold 2,048 values or more leave MMVQ
earlier: Q5_K at 3 columns, the Q6_K output matrix at 4, Q8_0 at 5, all within
Phase A's depths. Those with shorter rows (the Q6_K `hc_*_up`, 256 values; the
Q8_0 `ffn_down_shexp`, 512) stay in MMVQ up to 8, as do the MTP layer's Q5_K
experts. At four and eight in flight every MTP verification batch is already
past the expert boundary.

Upstream #33673, an illegal memory access with MTP, first reported at depth 2
or more and since reproduced at depth 1 and with one slot, is in this build.
One reporter's card was overclocked; another, at stock clocks on an RTX 4090,
crashed at depth 2, at depth 1, and with CUDA graphs off. This card runs with
clock offsets, so a crash of that kind here cannot be put on either the build
or the offsets alone. #33778, a fix to the MTP head merged after this build,
is not in it. When a speculative type fails to initialise, the server carries
on without speculation and says so only in its log
(`tools/server/server-context.cpp:1528-1549`).

**How every run works.** The server, requests and counting are Phase A's as
revised after its pilot, unless a run says otherwise: `llama-server` at
a274a3948 with Phase A's argv, MT-Bench's 40 first turns, temperature 0, seed
42, `max_tokens` 512, no `logprobs`, no prompt cache, one slot, thinking at
the template's default (effort "high"), one request at a time after a warm-up.
The clock offsets are as in every phase, checked with `bench/gpu_state.sh
--expect` before and after each run and after any crash; a failed check stops
the run. Nothing else runs on the host, no agent included. The session that
starts a run makes no tool call until it ends, and the driver records the
host's processes at the start and at the end. Driver `bench/run_d.sh`
(`D_RUN=d1`, `d2` or `d3`; `D_PILOT=load`); report `analysis/d_report.py`.

**What counts.** A speculative arm-run counts only if its log shows its type
starting: an `adding speculative implementation '<type>'` line, `speculative
decoding context initialized`, a `statistics <type>: #calls(b,g,a)` line
(`common/speculative.cpp:3749`), no such lines for any other type, and no
`failed to initialize` or `speculative decoding not supported by this context`
line. The n-gram or drafter parameters it logs must be the registered ones. A
baseline counts only if it drafted nothing and its log has no speculative
lines. An arm-run at N in flight counts only if its log shows N slots of 16384
tokens and its client had N requests in flight. An `ignore_eos` arm-run counts
only if every request reached 512 tokens. As in Phase A, an MTP arm-run whose
acceptance collapses below 0.01 does not count and is run again, except in D3.

**Crashes.** A crash is a server that does not become ready within 300 s, dies
while serving, or fails a request, the warm-up included: an HTTP error, a
response that cannot be read, or no answer within 900 s. A server that dies
after its last answer is not a crash, as in Phase A. A speculative type that
does not start is not a crash: the server runs without it, the arm-run does
not count, and an arm left with fewer than four counted blocks is not judged.
A baseline arm-run that crashed, did not count or did not run is run up to
twice more after the square; any other arm once. A speculative arm with
crashes in two or more blocks of a run is reported as failing, or, when any of
those crashes is an Xid 109, as crashing, cause not separable from the host.
An Xid 109 against its server counts toward this only where no baseline of the
same run (in D3, at the same level) has one. Either way its predictions are
not scored. Any other crash costs only its block. A baseline that fails this
way leaves every arm compared with it not judged: in D1 an arm is compared
with both baselines, in D2 with the one of its stopping mode, in D3 with the
one at its level.

**Stopped runs.** Besides a failed clock check, the driver stops a run when a
GPU or host sampler dies, when a runner invocation leaves neither end marker,
when half or more of the square's first arm-runs do not count for one reason,
other than a crash or a collapse, that every baseline arm also has, or when
the harness cannot go on (a sampler or runner that does not start, a retry
list that cannot be computed, or a listed retry that left no directory or end
marker); the reason is written to the run's directory. A stopped run gets no
verdicts. What it holds is described, and it is run once more from the start
with the same seed after its cause is fixed. If that run stops too, its rows
in the table say so.

No verdict is computed from a run without `RUN_COMPLETE`, with a manifest that
differs from the registered one, with more than four prompts left out, or with
a crashed arm-run and an unreadable kernel log.

**Analysis.** As Phase A: for each arm against no speculation in the same
blocks (both baselines where there are two, or the one that counted in a
block), the mean over prompts of the per-prompt log ratio, with Phase A's
prompt and block terms and Welch-Satterthwaite degrees of freedom; Bonferroni
over the run's comparisons; faster or slower when the interval excludes 1. An
arm with fewer than four counted blocks is not judged and its predictions are
not scored. A prompt is left out if any counted request for it generated fewer
than 32 tokens or ended other than by length or stop.

Described for every arm: for MTP, drafted and accepted tokens, verification
steps and acceptance by position from the server log; for the n-gram and
draft-model arms, drafted and accepted totals from the responses, since their
logged counts do not match the responses' when the server checkpoints, and no
breakdown by position; the step cost (tokens per step over the ratio); length
against the baseline; clocks, power and the power-cap bit inside decode
windows (`analysis/a_more.py`'s method); the preceding arm's temperature; and
every Xid line.

**Load pilot.** Before the runs, each new server configuration (the external
drafter, MTP depths 7 and 8, the three n-gram types, thinking off, four and
eight in flight) is started once and sent two requests, to see that it loads
and to record its peak GPU memory (from the runner's own sampler), the
speculation-start line, the per-slot context, the drafter's compatibility and
how long it takes to load. It keeps nothing from which a decode rate could be
derived, and the GPU and host samplers do not run during it. An arm whose
server does not start or fails its warm-up stays in the square and comes under
the crash rule; one whose speculative type does not start stays too and is not
judged. The pilot changes nothing else.

### D1: drafting methods, one request at a time

Eight arms, one Williams square of eight blocks, seed 20261209:

- no speculation, twice (baseline and baseline-b, the same server);
- MTP at depths 7 and 8;
- `ngram-cache`;
- `ngram-mod`, with qwen3.6's setting (`--spec-ngram-mod-n-match 24
  --spec-ngram-mod-n-min 48 --spec-ngram-mod-n-max 64`);
- `ngram-map-k4v` (`--spec-ngram-map-k4v-size-n 12
  --spec-ngram-map-k4v-size-m 8`);
- an external draft model at depth 4 (`-md`, `--spec-type draft-simple
  --spec-draft-n-max 4 --spec-draft-n-min 1 -ngld 99`).

The server logs the n-gram and drafter parameters in effect. There is no small
Qwen4. Qwen3.5-0.8B has the same vocabulary: llama.cpp's check compares token
text, which is identical, and does not compare the six tokens whose type
differs. The drafter is `ggml-org/Qwen3.5-0.8B-GGUF` at revision 1c0b5292,
file `Qwen3.5-0.8B-Q8_0.gguf`, 833,590,240 bytes, sha256
49738991d8d1441056f9048043a518bf61ff8c83bb51eed9b621358f7797da30. qwen3.6 and
#32776 used it at Q4_K_M, and qwen3.6 needed a BOS override that this pair
does not. It is a hybrid model too, and at this build the server saves the
state of both models at every draft-model step and restores both after a
rejection, so this arm is a weak analogue of qwen3.6's and its direction is
close to certain. It is run to measure how large the loss is.

Six comparisons: 99.17 % intervals. The two baselines' agreement is described
with a 90 % interval; unlike Phase A, no verdict rests on it.

Phase A's step cost, counted from its server logs (`analysis/a_more.py`), is
1.177 + 0.210 N plain-token times per step, and steps produced about 2.28
tokens from depth 3 on, the fourth position accepting in 0.021 of steps. More
positions should add almost nothing. If the cost stays linear, depth 7's ratio
is 0.82 to 0.91, taking 2.20 to 2.36 tokens per step and a cost 0.05 either
side of the line (`analysis/d_predictions.py`). Depth 8 crosses the kernel
boundary. There the qwen3.8 repository, for the dense Qwen3.8-27B at another
build on this host at stock clocks, found the step 26 % below its line, so
depth 8 gets no prediction; its ratio and its difference from depth 7 are
described.

**Predictions.** 1. MTP depth 7 is slower than no speculation, with a point
estimate that rounds to between 0.82 and 0.91. This tests the straight line
three depths beyond the data; it is not a confidence interval, and
`analysis/d_predictions.py` prints how the range moves with the fit. 2.
`ngram-cache` is slower than no speculation. 3. `ngram-map-k4v` is within +/-2
% of no speculation (two one-sided tests at 5 %, outside the Bonferroni
family). 4. The external draft model is slower than no speculation, with a
point estimate that rounds to between 0.25 and 0.60. qwen3.6 measured -71 to
-75 %; #32776 reports 0.41 to 0.60 for Qwen3.5 4B and 9B targets with this
drafter model at Q4_K_M, depth 3, thinking off and 160 tokens.

`ngram-mod` gets no prediction. On qwen3.6 it proposed 0.19 draft tokens per
generated token with thinking on and none with thinking off; D1 runs with
thinking on, but nothing shows whether Qwen4's text repeats itself as
qwen3.6's thinking did.

### D2: thinking off, free stop and equal length

Thinking is turned off per request with `chat_template_kwargs
{"enable_thinking": false}`. The template then says "Reasoning effort is set
to off." in its system line and ends the generation prompt with an empty think
block. (`reasoning_effort` "off" passed the same way fails with HTTP 500 at
this build, #33743.) A request that returns reasoning text is left out with
its prompt, in every arm.

With thinking off the arms stop where they like, and qwen3.6 found that this
moved the gains of its arms that draft from a model by 2.5 to 16.8 points. So
each arm also runs with `ignore_eos`, to exactly 512 tokens. That is not the
work a client receives: the target is not allowed to end, the MTP head may
still propose an end and have it rejected, and the text after the natural stop
is text no client would see. For each `ignore_eos` arm, the share of tokens
generated after the same arm's free-stop length for each prompt is described,
pooled over its requests.

Eight arms, one Williams square of eight blocks, seed 20261210: no speculation
and MTP at depths 1, 2 and 4, each stopping freely and each with `ignore_eos`.
Each MTP arm is compared with no speculation in the same stopping mode: six
comparisons, 99.17 % intervals. Both modes use one set of prompts: a prompt
left out in either mode is left out of both.

Predictions:

5. With `ignore_eos`, MTP depths 1 and 2 are faster than no speculation.
6. With `ignore_eos`, depth 4's ratio is below depth 2's (their ratio's
   one-sided 95 % upper bound below 1).

Depth 4 with free stop is qwen3.6's condition. It gets no prediction, since
qwen3.6's -8.2 % did not survive its own length matching.

### D3: requests in flight

Concurrency becomes a property of the arm, so that all levels run in one
invocation; qwen3.6 ran each level as its own invocation and found the spread
between invocations larger than the intervals within one. An arm at N in
flight runs its server with `--parallel N -cb -c 16384N`, so every slot keeps
16384 tokens, and its client keeps N requests in flight after a warm-up of N
requests at once. One in flight is Phase A's server. The levels therefore
differ in the server too (slots, context and recurrent states): the comparison
is of an N-slot server kept full against a one-slot server.

Eight arms, one Williams square of eight blocks, seed 20261211: no speculation
at 1, 4 and 8 in flight; MTP depth 2 at 1, 4 and 8; MTP depth 1 at 1 and 8.

The measure is the arm-run's rate while the server is full: tokens generated
from the first request sent until the queue is empty and the first client
worker goes idle, over that time. A request still running when the window ends
counts as if its tokens came evenly over its decode time. At one in flight the
window is the whole arm-run, so the rate includes prompt processing, unlike
D1's and Phase A's. The arm-run's whole aggregate rate, tail and prompt
processing included, is described.

For each block, the log ratio of an MTP arm's rate to no speculation's at the
same level; the mean over blocks with a t-interval; and the same for the
interaction, the ratio at N in flight over the ratio at one. Five ratios and
three interactions: 99.375 % intervals. An interaction is judged only with
four blocks common to its two arms and both arms judged. These intervals are
over blocks only, so they hold for these 40 prompts. The rule that leaves
prompts out does not apply: prompts that would have been left out are listed,
and their number does not affect the verdicts. With eight blocks and an
assumed per-block spread of 2 %, the half-width is about 2.7 %. qwen3.6's
three repeats per level spread more (log SD 3.8 % at four, 8.2 % at eight),
which would give 5.2 and 11.2 %, and an interaction is wider than either of
its ratios.

In D3 an MTP arm-run whose acceptance collapses counts and is reported, since
that collapse (#27572, closed without a fix) is one of the things measured. A
crashed one is run again, and the crash rule applies per level.

Predictions:

7. With one in flight, MTP depths 1 and 2 are faster than no speculation.
8. The gain of depth 2 shrinks with eight in flight: its interaction's
   interval lies below 1.

The ratios at four and eight in flight get no directional prediction: qwen3.6
measured +3.4 % and -7.6 % for depth 2, with three repeats each, and an
upstream pull request (#33738, an AMD R9700 with Vulkan) measured -15 % for
depth 1 at four.

### What the phase decides

Only the table of conditions above, filled in. Later phases keep Phase A's
choice of depth 1 for speculation at one request at a time, provisional until
A2.

**Not in this phase.** DFlash2 has a Qwen4 drafter, but at this build the
features it receives are not the ones it was trained on (#33695, open); it
needs a build with that change and its own baseline. `p_min` truncation, long
contexts with speculation and the MTP head's precision are later phases. A
replication of Phase A's depth 1 is A2's.

**Cost.** About 5 h for D1, 2.5 h for D2 and 2 h for D3, run one after
another, each started by the driver's checks.

### History of this text

All times 2026-12-05 unless marked. The first two versions were amended
locally and never pushed; their text is in `registration_drafts/`. Every
revision after the first came from reviews of the text and the harness. No
GPU run has taken place since 22:13.

| time | commit | what changed | what had run by then |
|---|---|---|---|
| 21:32 | 6dbacd7 | first draft | nothing |
| 21:47 | bfbdfa3 | rewritten from a design review; predictions 1 to 8 took their present form | the first smoke test (ten short prompts, 64 tokens, one block of the new arms) had started at 21:43 and was printing rates |
| 22:22 | fc3ca55 | D1's comparisons seven to six, a source line range, the prompt rule off in D3, D3's failing rule loosened | a first load pilot (22:00 to 22:07) and three more smoke tests (22:08 to 22:13), one of which crashed at eight in flight with MTP depth 2 (Xid 109) |
| 22:57 | 972c9da | the loosening withdrawn, the Xid 109 rule added in D3, this history begun | |
| 23:08 | 1219fa9 | qwen3.8's figure measured on this host, not provably this card | |
| 12-06 00:07 | 304b1dc | four rules stated as the harness applies them | the smoke tests' output deleted, because it held rates |
| 12-06 00:30 | 68de2bf | the driver's stops, one crash rule for every run, the counting conditions and the definition of a crash written down, no samplers in the load pilot; predictions 1 and 4 judged on the estimate rounded to two decimals, which widens their ranges by 0.005 at each end | |
| 12-06 00:53 | 11fc48e | a failing baseline affects only the arms compared with it | |
| 12-06 01:07, 02:47 | ce502bd, 9b7aa7e | the common-cause stop | |
| 12-06 02:54 | f271f8b | rearranged for reading; no rule changed | |
| 12-06 02:58 | 7d6556b | a crash also covers a server not ready within 300 s, an unreadable response and the warm-up; a type that does not start is not a crash; the driver's other stops listed; a crashed baseline with an unreadable kernel log also blocks verdicts | |
| 12-06 03:09 | 4c1301f | statements the rearrangement had dropped restored | |
| 12-06 | this version | wording from a review of the text; the drafter's step described exactly; the arms behind each row of the table named | |

bfbdfa3 and fc3ca55 each opened by saying they were registered before any
Phase D data, which was false when each was committed; fc3ca55 also carries
the first draft's author time.

What was seen. The author of this text read no smoke or pilot output. Prediction
1 took its present form at 21:47 from the design review, while the first smoke
test was printing rates for depths 6 and 8 that the author had not read; no
prediction's range has changed since, except the rounding above. The
implementing agent's report, read before fc3ca55, gave counts from the smoke
tests and the first pilot: drafted and accepted tokens for some arms (the
drafter accepted 243 of 800 drafted tokens, `ngram-cache` drafted 653,
`ngram-mod` and `ngram-map-k4v` none on the short prompts), response lengths
with and without `ignore_eos`, the slots and peak memory at four and eight in
flight (22,809 MiB at eight), and the crash. It gave no decode rate or time.
The reviews that followed read the smoke and pilot records to check the
harness; none reported a rate. The first load pilot kept per-thread CPU times
from which rates could have been derived; they were not used and are deleted,
and the pilot is run again with records that no longer keep them. The deleted
smoke output held the record of the crashed smoke arm-run and the comparison
of logged and returned acceptance counts behind the sentence on logged counts
in "Analysis"; only the excerpts in `tests/fixtures/phase_d_logs/` remain.

What the design review of the first draft changed. D2 tested only depths 1 and
2, which qwen3.6 found faster, and quoted its depth-4 loss without the length
matching that removed it; it now has depth 4, and a prediction that compared
D2 with Phase A across sessions is gone. D3 stopped at four in flight, where
qwen3.6 found a gain; it now reaches eight. The draft compared directions for
every condition, including ones qwen3.6 never showed slower; the table now
says which it did. Depths 6 and 8 were predicted from a straight line that
crosses the expert matmuls' kernel boundary at depth 8; depth 7 replaces 6,
and depth 8 is described. Depth 1, meant as a replication, was judged against
an interval that leaves out the spread between sessions; it is left to A2. A
collapse of acceptance would have been rerun away in D3; it now counts there.
Baselines get two retries and D1 a second baseline, since losing the only
baseline loses a whole block. The load pilot was added, and the drafter's
hash.

What the reviews of the harness changed, before D1, D2 or D3 ran. An Xid 109
counted as a host fault everywhere, which would have hidden the crash #33673
describes; it no longer does on its own, and crashes in two or more blocks
report an arm as failing or crashing in every run. A request with reasoning
text no longer voids a whole D2 arm-run. The server log's acceptance counts
are used for MTP only. The pilot could not in fact remove an arm; an arm whose
server cannot start is kept and comes under the crash rule. The driver's
stops are stated. Several quotations of upstream reports, qwen3.6 and qwen3.8
were corrected.

### Phase D results, 2026-12-07

Runs `results/d1_20261206_191559`, `results/d2_20261206_230950` and
`results/d3_20261207_020901`, on main at c60056d, one after another from
2026-12-06 19:15 to 2026-12-07 04:18, after the load pilot
(`results/pilot/dload_20261206_190629`). Reports:
`analysis/d_report_d1_20261206_191559.md`,
`analysis/d_report_d2_20261206_230950.md` and
`analysis/d_report_d3_20261207_020901.md`, generated after 3da5829, which is
why each notes that the runner that ran differs from the one in this tree;
that change touched only the load pilot's records. Each run wrote
`RUN_COMPLETE` and gives verdicts; none was stopped. The chain that ran them
(`results/overnight_chain_20261206.log`) first started all three straight
after the load pilot, and each exited with status 2 before writing anything;
the chain's console, since overwritten, showed the preflight check refusing
them because the one-minute load average was 1.02, above its limit of 1.0. A
second chain waited for the load to fall below 0.5 before each run: D1 started
a minute later at 0.41, D2 and D3 a minute after the run before, at 0.37 and
0.35.

The load pilot started all thirteen configurations; none crashed, every
speculative type started, every level had its slots of 16384 tokens, and the
largest peak in its records (`peak_mib`) was 22,809 MiB, MTP depth 2 at eight
in flight. The registration let the pilot keep nothing from which a decode
rate could be derived, but its records kept the number of half-second memory
samples taken during each arm-run, which times the arm-run (load, warm-up and
two requests) to about half a second. It was not used; it is still in the
committed records, and the harness no longer writes it (3da5829).

D1 counted 60 of 64 cells, D2 59 and D3 59.

The table of conditions, filled in:

| condition | qwen3.6: shown slower there? | here | same direction as qwen3.6 |
|---|---|---|---|
| `ngram-cache` | yes | slower: 0.7316 (0.7035 to 0.7609) | yes |
| `ngram-mod`, lookup 24, drafts 48 to 64 | yes | slower: 0.9953 (0.9914 to 0.9992) | yes |
| `ngram-map-k4v`, drafts of 8 | no | within +/-2 %: 0.9993 (90 %: 0.9931 to 1.0055) | - |
| external draft model | yes | slower: 0.5119 (0.4583 to 0.5718) | yes |
| MTP depth 8, thinking on | yes, once | slower: 0.8394 (0.7924 to 0.8892) | yes |
| MTP depth 4, thinking off | not after matching length | faster: 1.1401 (1.0624 to 1.2234) free stop, 1.1220 (1.0522 to 1.1965) with `ignore_eos` | - |
| MTP depth 2 with requests in flight | at 8 only, in two of three repeats | faster at one, 1.3043 (1.3013 to 1.3073), and at four, 1.1388 (1.1328 to 1.1448); at eight, crashing, cause not separable from the host | - |

Ratios are to no speculation in the same blocks: of decode rate in D1 and D2,
of the rate while the server is full in D3. Intervals are 99.17 % in D1 and D2
and 99.375 % in D3 unless marked; qwen3.6's figures and their sources are in
the table under **Question**.

On Qwen4, with this build on this host, every condition under which qwen3.6
showed speculation slower and that could be judged here is slower here too:
`ngram-cache`, `ngram-mod`, the external draft model (registered as a weak
analogue, Qwen3.5-0.8B for Qwen4) and MTP at depth 8. The other rows are
reported without a comparison, as registered: `ngram-map-k4v` was within 2 %
of no speculation, MTP at depth 4 was faster with thinking off, and MTP at
depth 2 was faster with one and with four requests in flight. At eight in
flight both MTP arms crashed in three blocks each, which the registered rule
reports instead of a ratio; depth 2's estimate there, from the six blocks in
which it counted, is 1.1101.

| prediction | result |
|---|---|
| 1. MTP depth 7 slower, point estimate 0.82 to 0.91 | holds: 0.8764 (0.8259 to 0.9301) |
| 2. `ngram-cache` slower | holds |
| 3. `ngram-map-k4v` within +/-2 % | holds |
| 4. external draft model slower, 0.25 to 0.60 | holds: 0.5119 |
| 5. with `ignore_eos`, MTP depths 1 and 2 faster | holds: 1.3040 and 1.3514 |
| 6. with `ignore_eos`, depth 4 below depth 2 | holds: 0.8302, one-sided upper bound 0.8482 |
| 7. at one in flight, MTP depths 1 and 2 faster | holds: 1.2730 and 1.3043 |
| 8. depth 2's gain shrinks at eight in flight | not scored: depth 2 at eight is crashing |

Described, not registered:

- **D1.** Steps at depths 7 and 8 produced 2.2858 and 2.2799 tokens; the
  positions past the fourth added almost nothing (acceptance 0.005 and less).
  The step cost was 2.608 at depth 7 and 2.716 at depth 8, and depth 8 decoded
  at 0.9577 of depth 7's rate (95 %: 0.9451 to 0.9705). `ngram-cache` drafted
  93,170 tokens and had 0.123 of them accepted; `ngram-mod` drafted 1,757
  tokens in all and `ngram-map-k4v` 1,704. The external drafter had 0.353
  accepted, at a step cost of 3.485 plain-token times. The two baselines
  agreed (0.9993) and gave identical text in 280 of 280 requests.
- **D2.** No request returned reasoning text. Two prompts, mt131_extraction
  and mt132_extraction, were left out under the registered rule (a request
  with fewer than 32 tokens or an end other than length or stop), leaving 38.
  Acceptance with thinking off was 0.821, 0.596 and 0.324 at depths 1, 2 and
  4. Phase A's, with thinking on, were 0.798, 0.581 and 0.319, but that is
  another session, 40 prompts rather than 38, and reasoning text rather than
  answers, so the two are not compared. The free-stop ratios were 0.3 to 1.6 %
  above the `ignore_eos` ones, and 34 to 36 % of an `ignore_eos` arm's tokens
  came after its free-stop length.
- **D3.** At one in flight the measure covers the whole arm-run, prompt
  processing included, so depth 2's 1.3043 there is not Phase A's 1.3536.
  Depth 2's ratio at four in flight was 0.8731 times its ratio at one (0.8681
  to 0.8782). Acceptance hardly moved with the level: 0.581, 0.579 and 0.578
  for depth 2 at one, four and eight. At eight in flight 10 to 16 % of a
  window's tokens came from requests still running at its end, counted as if
  spread evenly, and peak memory reached 22,857 MiB.
- **Crashes.** Every arm-run that crashed did so with an Xid 109 against its
  own server: 18 of 78 arm-runs in D1, 21 of 80 in D2 and 19 of 78 in D3,
  baselines among them (7, 5 and 7); Phase A had 9 of 42 and A2 11 of 44
  (`analysis/crash_summary_20261207.md`). In A2, D1 and D2 most came at
  mt105_reasoning, mt132_extraction, mt134_extraction and mt124_coding; in D3
  they were spread over 13 prompts, coding prompts most often. Both MTP arms
  at eight in flight crashed in three blocks each; the baseline at eight had
  none, and the baseline at one in flight crashed in four. The prompts run in
  one fixed order, so a prompt and its position in the arm-run are not
  separated. Nothing here says whether the offsets, the build, the prompts or
  the position cause them.

Two shell loops ran on the host during these runs; see the erratum below. The
card ran with the clock offsets throughout, as in every phase, and all of this
is one build.

### Erratum: two shell loops ran on the host during measurements, 2026-12-07

Every phase's registration says that nothing runs on the host during a
measurement beyond what the phase puts there. Two shell loops did:

- One from another project, `while pgrep -f "rsync --server" ...; do sleep 10;
  done`, started 2026-11-26 00:34 with init as its parent. Its pattern
  matched its own command line, so it never ended. It ran through every phase
  of this repository, L1 to D3, and was stopped on 2026-12-07 at about 04:46.
- One left by a review agent of this work, `until [ -s ... ] && ! pgrep -f
  ...; do sleep 5; done`, started 2026-12-06 at about 03:05, which matched
  itself the same way. It ran through A2, Phase D's load pilot and D1 to D3,
  and was stopped at 04:29.

Both show in every `ps_start.txt` and `ps_end.txt` that the Phase D driver
wrote, which were not read until a review after D3; L1 to L3, A, A2 and B kept
no process snapshot, and their overlap follows from the start times. Each loop
woke every 5 or 10 s to run `pgrep` and `sleep`. No phase ran without the
first loop, so these data cannot show what it changed. An idle interactive
session of another project was also open during Phase D. Both stops are
recorded in `HOST_CHANGES.log`.

## Phase E: truncating MTP drafts with p_min

Registered 2026-12-07, after Phase D's results and before any Phase E data: no
Phase E run, smoke test or pilot had taken place when this was first
committed. Its first version (b9c66ad, first committed as 0aea356) was revised
after design reviews, still before any Phase E run; each version is a commit
(28cceb2, c649912 and 56ca263). The harness is written after this text; any
later revision is listed at the end of this section with what had run by then.

**Question.** Deeper MTP drafts are worth less here: in Phase A, given that
the third position was accepted, the fourth was accepted in 0.201 of steps,
and each drafted position costs about 0.21 plain-token times, 0.10 of it
drafting and 0.11 verification (`analysis/a_more_a_20261205_144004.md`). In D1
depths 7 and 8 were slower than no speculation. `--spec-draft-p-min P` ends a
draft at the first position whose top candidate falls below P. This phase asks
two things, for one request at a time with thinking on: whether a truncated
draft at depth 2, 4 or 8 is faster than depth 1 without truncation, the
setting later phases use; and whether, once drafts are truncated, the depth
cap still matters, that is, whether depths 4 and 8 run alike.

**What p_min does at this build.** In the MTP drafter
(`common/speculative.cpp`, `common_speculative_impl_draft_mtp`), at each
position, after the draft head has run (around line 2307), the top candidate's
probability is compared with p_min (around line 2340); below it the draft ends
without that position. The check applies from the first position. The GPU
keeps the head's ten largest logits (draft backend sampling, on by default,
`backend_sampling=1` in the log) and the CPU chain, top-k 10 then dist
(`common/sampling.cpp`, around line 410), turns them into probabilities: the
top candidate's share among those ten at temperature 1, at least its
probability over the whole vocabulary; the request's temperature does not
enter. With n_min 1, a cut at the first position leaves an empty draft: that
step decodes one token after the head has run once for the draft, and the head
then runs on the decoded token as after every target pass
(`tools/server/server-context.cpp`, around line 4733). A cut later keeps the
positions before it and saves the later head passes and the verification of
what it removes. The recurrent-state buffer is sized by n_max whatever p_min
is (`common/common.h`, `need_n_rs_seq`), so a truncated depth 8 keeps depth
8's memory. With p_min 0, as in every phase so far, nothing is cut.

**Arms.** Ten arms, one Williams square of ten blocks, seed 20261213: no
speculation twice (baseline and baseline-b); MTP without truncation at depths
1 and 2 (`spec-mtpe-n1`, `spec-mtpe-n2`); and MTP at depths 2, 4 and 8 with
p_min 0.3 and with p_min 0.75 (`spec-mtpe-n2-p30` to `spec-mtpe-n8-p75`). The
untruncated arms keep Phase A's `--spec-draft-p-min 0`. 0.75 was upstream's
default before it became 0 (the qwen3.6 repository's ERRATA A8); 0.3 is where
the model below puts depth 2's gain over depth 1 highest, level with 0.2.
Everything else is Phase D's, as run in D1: thinking at the template's
default, 512 tokens, MT-Bench's 40 first turns, one request at a time. Driver
`bench/run_d.sh` with `D_RUN=e1`; report `analysis/d_report.py`.

**Rules.** Phase D's "How every run works", "What counts", "Crashes" and
"Stopped runs" apply unchanged, with this phase's arms. Its "Analysis" applies
for the estimator, the four-block rule and the prompts left out; comparisons
against no speculation are described, not judged, and the three families
below replace its Bonferroni family. Its "Load pilot" applies, with the counts
below kept; a pilot server that does not start or crashes fails the control.
A speculative arm-run's log must show `n_max=<depth>, n_min=1` with
`p_min=0.30`, `0.75` or `0.00` as its arm sets, and `backend_sampling=1`. A
truncated arm-run that drafted fewer than 0.05 tokens per step is handled as
Phase D handles an arm-run with acceptance below 0.01: the floor catches a
head that has stopped drafting, far below the model's lowest, 0.80 per step.

**Steps.** In every MTP arm a step is a target forward pass after the first
token, n - 1 - accepted per request. The server counts only steps with a
draft as accept calls, and calls the drafter on every step that has room for
a draft. Described for each arm: the share of draft calls that returned no
draft, (draft calls - generated drafts) over draft calls; drafted tokens per
step and per step with a draft; accepted tokens per step; acceptance
(accepted over drafted); acceptance by position over steps with a draft; and
the step cost (tokens per step over the ratio).

**Load pilot and positive control.** Before the run, the load pilot starts the
eight MTP arms and sends each two requests, as in Phase D, and keeps per
request the server's counts of draft calls, generated drafts, drafted tokens
and accepted tokens, and the tokens the request generated, which carry no
time. `bench/e_control.py` then checks, over each arm's two requests, that
every truncated arm's log shows more draft calls than generated drafts, that
its drafts average fewer tokens than the depth less 0.1 (less 0.5 at depth 8),
and that it drafted at least 0.05 tokens per step; and that both untruncated
arms show draft calls equal to generated drafts and drafts averaging at least
the depth less 0.05. Over any two consecutive requests in the 76 untruncated
MTP logs of Phase A, A2 and D1 the calls equal the drafts, and drafts average
at most 0.005 below the depth at depth 2, 0.017 at depth 4 and 0.063 at depth
8 (`analysis/e_known_negative.py`); the model puts truncated drafts that are
not empty at least 0.22 below it. Phase E runs only if every check holds;
otherwise the counts are reported and the phase does not run.

**Analysis.** Ratios between arms as in Phase A: per prompt the log ratio of
the two arms' decode rates in each block in which both counted, averaged over
blocks and then prompts. A prediction whose comparison involves a failing or
crashing arm is not scored. Three families, each with Bonferroni within it:

- Against the setting in use: the six truncated arms against `spec-mtpe-n1`,
  99.17 % intervals. An arm is shown faster when the lower bound is above
  1.02, about the margin Phase A's rule used to keep depth 1 over depth 2
  (there 0.98 on the smaller depth's side).
- Truncation at depth 2: `spec-mtpe-n2-p30` and `spec-mtpe-n2-p75` against
  `spec-mtpe-n2`, 97.5 % intervals; faster, slower or not shown either way.
- The depth cap under truncation: depth 8 against depth 4 at p_min 0.3 and at
  0.75, two one-sided tests at 2.5 % each (5 % shared over the two
  comparisons), that is a 95 % interval inside 0.98 to 1.02 for "within +/-2
  %".

Every arm against no speculation, `spec-mtpe-n2` against `spec-mtpe-n1`
(already decided by Phase A and A2), and the step counts above are described.
No family compares with no speculation, so a baseline failing under the crash
rule makes only those described comparisons incomplete; it takes no arm out of
the families.

**Decision.** For one request at a time with thinking on: among the truncated
arms shown faster than `spec-mtpe-n1`, leaving out a depth-2 arm shown slower
than `spec-mtpe-n2` in the second family, later phases use the smallest depth
with its p_min; at that depth, if both p_min remain, the one with the higher
point estimate. If none remains, if `spec-mtpe-n1` is not judged, or if the
run gives no verdicts, depth 1 without truncation stays. If the chosen arm is
at depth 2 and the second family does not show it faster than `spec-mtpe-n2`,
the report says its gain over depth 1 is not shown to come from truncation.
Phases with requests in flight or with thinking off keep depth 1 without
truncation.

**Predictions.** From `analysis/e_predictions.py`, a rough model on Phase A's
step cost and acceptance with the drafter's confidence assumed calibrated,
Beta-distributed and independent across positions (the script states every
assumption; Phase A did not measure the confidence, so the model is a
derivation, not evidence). The ranges are the lowest and highest over the six
settings of its two unknowns; the second range in brackets has a step without
a draft cost 1.1 + d plain-token times instead of the fit's k0 + d.

1. `spec-mtpe-n2-p30` is shown faster than `spec-mtpe-n1` (model 1.045 to
1.075; 1.049 to 1.082). Shown faster needs a point estimate above about 1.04
at D1's precision for two MTP depths; the model's range starts at 1.045, so a
failure at its low end can be noise. 2. `spec-mtpe-n2-p30` against
`spec-mtpe-n2`: the point estimate rounds to between 1.00 and 1.04 (model
1.008 to 1.038; 1.011 to 1.044). 3. `spec-mtpe-n2-p75` is not shown faster
than `spec-mtpe-n2` (model 0.896 to 1.001; 0.913 to 1.015). 4. Depth 8 against
depth 4: the point estimate rounds to between 0.98 and 1.01 at p_min 0.3 and
between 0.99 and 1.01 at 0.75 (model 0.982 to 0.996 and 0.999 to 1.001). The
third family's test is predicted to show "within +/-2 %" only at 0.75: at D1's
precision for two MTP depths (depth 8 against depth 7, 95 %: 0.9451 to 0.9705)
a 95 % interval lies inside 0.98 to 1.02 only for a point estimate between
about 0.993 and 1.007, and most of the model's range at 0.3 is below that.

No prediction is made for the p_min 0.75 arms against `spec-mtpe-n1` (model
0.921 to 1.037; up to 1.051), either side of the threshold, nor for
`spec-mtpe-n4-p30` and `spec-mtpe-n8-p30` against it (model 0.972 to 1.065; up
to 1.072). The model's untruncated ratios, 1.295, 1.343, 1.247 and 1.128 at
depths 1 to 4, sit 0.4 to 0.8 % below Phase A's (1.3058, 1.3536, 1.2520,
1.1366); they agree by construction, since the inputs are Phase A's, and test
nothing about truncation. In D1's depth-8 logs the fifth position was accepted
given the fourth in about a quarter of steps (0.005 against 0.021, at the
logs' three decimals), near the model's 0.201; the sixth rests on a handful of
acceptances.

The closest earlier result is the qwen3.8 repository's Phase B, MTP on another
model at another build (`results/phase_b.json` there, mean decode rate over 75
requests per arm, not a registered comparison): at depth 3, p_min 0.75 was
6.5 % below p_min 0 (58.46 against 62.53 tokens/s); at depth 7 it was 28 %
above (57.29 against 44.82); no truncated arm there was above untruncated
depth 3.

**Not in this phase.** Other values of p_min, truncation with requests in
flight or with thinking off, and long contexts.

**Cost.** Ten arms in ten blocks, about 5 to 6 h with retries.

**Revision after the harness was written, 2026-12-07.** In 1de9bf7, after code
reviews of the harness and before any Phase E run, pilot or smoke test: the
third family's level is stated as shared over its two tests (it was already
2.5 % per side), and a failing baseline is stated to take no arm out of the
families, as the harness already read it; the opening's list of versions,
which said two and named two, became a list of three. None of this changes
what the harness computes.

### Phase E results, 2026-12-07

Run `results/e1_20261207_065552`, on main at 8af399b, 06:55 to 11:51, after
the load pilot `results/pilot/eload_20261207_063650` on the same commit.
Report: `analysis/d_report_e1_20261207_065552.md`. The run wrote
`RUN_COMPLETE` and gives verdicts.

The chain that ran them started twice (`results/chain_e_20261207/`). The first
start ran the load pilot, 06:36 to 06:42, and the positive control passed:
every truncated arm had more draft calls than generated drafts and drafts
shorter than its depth, and both untruncated arms had calls equal to drafts
(`e_control.json` in the pilot's directory). Its e1 was then refused at
`run_d.sh`'s preflight, "the runner's tests do not pass", before anything was
written. At 8af399b the preflight discarded the suite's output, so which test
failed is not known. Afterwards the suite passed every time it was run: once
alone, once with the chain's environment variables, once inside a copy of the
driver stopped after its tests, and four times at once, which ended at
06:53:02, 40 s before the second start (their output and exit codes are in
`results/chain_e_20261207/reruns/`, the time from the files' modification
times, which git does not keep; the first three left no file). The second
start reused the first start's pilot, which the registration does not rule out
and which the driver accepts only for a pilot on the same commit, with no
modified tracked file, whose control passed (`bench/run_d.sh`,
`bench/e_control.py --require`); it ran the suite once with its output kept
(passed) and started e1 at 06:55.

97 of 100 cells counted: `spec-mtpe-n2`, `spec-mtpe-n2-p30` and
`spec-mtpe-n2-p75` rest on nine blocks each, the others on ten. 22 of the 119
arm-runs crashed, each with an Xid 109 against its server
(`analysis/crash_summary_20261207.md`). No arm is failing or crashing under
the crash rule, but only because `baseline-b` had an Xid 109 in blocks 0 and
1, which keeps the other arms' Xid 109s from counting. Without that,
`spec-mtpe-n1`, `spec-mtpe-n2-p30`, `spec-mtpe-n2-p75`, `spec-mtpe-n4-p75`
and `spec-mtpe-n8-p75`, with first-attempt crashes in two to five blocks,
would be crashing and no prediction would be scored. The three p_min 0.75
arms had 11 of the 19 first-attempt crashes in 30 of the 100 first attempts
(`spec-mtpe-n2-p75` 5 of 10), and 8 of the 22 crashes came at
mt124_coding; nothing here separates the cause. No prompt was left out.

Responses were 2.0 to 5.2 % shorter than without speculation (length ratios
0.9483 to 0.9798 by arm), and the decode-rate ratios include what that does.

`HOST_ACTIVITY.txt` found none of the processes it looks for outside the
driver's tree, at the start or the end. Two Claude Code processes were running
at both snapshots (`ps_start.txt`, `ps_end.txt`): the session that started the
chain, which made no tool call from starting it at 06:53 until the run ended,
and an interactive session of another project, whose activity in between was
not recorded. The system's man-db job ran once during the run, at 10:18:41
(`results/chain_e_20261207/timers_end_2.txt`).

| arm | decode-rate ratio to no speculation (described, 95 %) | against `spec-mtpe-n1`, 99.17 % |
|---|---|---|
| `spec-mtpe-n1` | 1.3069 (1.2857 to 1.3285) | - |
| `spec-mtpe-n2` | 1.3532 (1.3115 to 1.3963) | described: 1.0355 (95 %: 1.0175 to 1.0538) |
| `spec-mtpe-n2-p30` | 1.2283 (1.1787 to 1.2800) | 0.9393 (0.9053 to 0.9747) |
| `spec-mtpe-n4-p30` | 1.0148 (0.9744 to 1.0569) | 0.7765 (0.7465 to 0.8077) |
| `spec-mtpe-n8-p30` | 0.8899 (0.8652 to 0.9154) | 0.6809 (0.6648 to 0.6975) |
| `spec-mtpe-n2-p75` | 1.0267 (0.9887 to 1.0662) | 0.7857 (0.7598 to 0.8126) |
| `spec-mtpe-n4-p75` | 1.0007 (0.9680 to 1.0345) | 0.7657 (0.7438 to 0.7882) |
| `spec-mtpe-n8-p75` | 1.0024 (0.9711 to 1.0348) | 0.7670 (0.7474 to 0.7872) |

No truncated arm is shown faster than `spec-mtpe-n1`; each interval lies
below 1. Truncation at depth 2 is slower than none: `spec-mtpe-n2-p30` at
0.9075 of `spec-mtpe-n2` (97.5 %: 0.8925 to 0.9228) and `spec-mtpe-n2-p75` at
0.7590 (0.7458 to 0.7725). Depth 8 against depth 4 is within +/-2 % at p_min
0.75, 1.0017 (95 %: 0.9925 to 1.0111), and not at 0.3, where depth 8 is
slower, 0.8770 (0.8588 to 0.8956). The two baselines agreed (0.9997).

**Decision.** Depth 1 without truncation stays, in every later phase.

| prediction | result |
|---|---|
| 1. `spec-mtpe-n2-p30` shown faster than `spec-mtpe-n1` | fails: 0.9393 |
| 2. `spec-mtpe-n2-p30` against `spec-mtpe-n2` rounds to 1.00 to 1.04 | fails: 0.9075 |
| 3. `spec-mtpe-n2-p75` not shown faster than `spec-mtpe-n2` | holds |
| 4. depth 8 against depth 4 rounds to 0.98 to 1.01 at 0.3 and 0.99 to 1.01 at 0.75; within +/-2 % shown at 0.75 only | fails: 0.88 at 0.3; the second part holds |

The model put each truncated arm at p_min 0.3 at 0.97 to 1.08 of depth 1;
they were at 0.68 to 0.94.

Described, not registered:

- **Drafts.** At p_min 0.3, 0.036 to 0.041 of draft calls returned no draft;
  at 0.75, 0.380 to 0.395. At 0.75 acceptance was 0.848 to 0.892, against
  0.581 at depth 2 without truncation, and the first position was accepted in
  0.947 of the steps that had a draft, against 0.798 at depth 1 and 0.784 at
  depth 2 without truncation; at 0.3 the first two positions were accepted in
  0.797 to 0.809 and 0.364 to 0.372 of them, against 0.784 and 0.376. Depth 8
  at 0.75 drafted 0.920 tokens per step, depth 4 0.911.
- **Where the time went** (`analysis/e_more.py`, output in
  `analysis/e_more_e1_20261207_065552.md`). A step's time is split into
  drafting, the server's own timer around the draft call, and the rest, the
  step time less drafting; the rest is a residual, not a measured component,
  and holds the target's verification, the draft head's re-run over the
  verified tokens after every target pass (`common_speculative_process`, which
  the server does not time), and everything else the server does per step.
  Against untruncated depth 2, both truncated depth-2 arms spent no more time
  drafting (1.733 and 1.471 ms against 1.754 ms) and more on the rest (12.353
  and 12.428 ms against 11.084 ms), though the target was given fewer tokens a
  step (2.789 and 1.855 against 2.997). `spec-mtpe-n2-p75` gave the target
  fewer tokens a step than depth 1 (2.000), and its rest was still 2.4 ms
  longer (9.998 ms at depth 1). Against depth 1, every truncated arm also
  spent longer drafting. The registration expected a cut to save the later
  head passes and the verification of what it removes; drafting time fell, the
  rest of the step did not. A truncated arm's verification width changes from
  step to step, where an untruncated arm's stays at its depth plus one except
  near a response's end. Whether that change is what costs the time, for
  instance by stopping CUDA graphs from being reused in the target's pass or
  in the head's re-run (the build has `USE_GRAPHS = 1`), was not tested.

The card ran with the clock offsets throughout, as in every phase, and all of
this is one build.

## Phase F: CUDA graphs and truncated MTP drafts

Registered 2026-12-07, after Phase E's results and before any Phase F data: no
Phase F run, smoke test or pilot had taken place when this was first committed
(b467190). It was revised after a design review, still before any Phase F run:
the truncated arm is depth 2 with p_min 0.3 instead of 0.75; the control's
limits, the second contrast and the reading table changed; and the pilot keeps
the graphs-reused line and reruns a crashed arm-run once, cells need the
untruncated widths 0.5 apart, and a counted arm-run's argv must have `-lv 4`.
A recheck then corrected the second contrast's weighting and the arms it
needs. The harness is written after this text; any later revision is listed at
the end of this section with what had run by then.

**Question.** In Phase E every truncated arm spent more time a step outside the
server's drafting timer than its verification width explains. `spec-mtpe-n2-p30`
gave the target 2.789 tokens a step, fewer than untruncated depth 2's 2.997,
and its rest of the step was 12.353 ms against 11.084
(`analysis/e_more_e1_20261207_065552.md`). This phase asks where that time goes,
for one request at a time with thinking on: to the CUDA backend running a step
eagerly and capturing its graph again when the graph changes shape, to llama
building the graph again, to the backend's comparison of every rebuilt graph
with the last one, or to none of these. It changes no setting: depth 1 without
truncation stays, as Phase E decided.

**What Phase E's logs already show.** Computed after Phase E's results, from
its logs, by `analysis/f_reuse.py` (output
`analysis/f_reuse_e1_20261207_065552.md`). The predictions below are derived
from it, so it does not test them. After each request the server prints
`graphs reused = N`, the target context's count of decodes whose llama graph
was reused (`tools/server/server-context.cpp:806-808`). Differenced per
request, over the steps:

| arm | target graph rebuilt, share of steps | rest above the line, ms | per rebuilt step, ms |
|---|---|---|---|
| `baseline` | 0.010 | - | - |
| `spec-mtpe-n1` | 0.015 | 0 (on the line by construction) | - |
| `spec-mtpe-n2` | 0.020 | 0 (on the line by construction) | - |
| `spec-mtpe-n2-p30` | 0.295 | 1.497 | 5.066 |
| `spec-mtpe-n4-p30` | 0.682 | 3.012 | 4.414 |
| `spec-mtpe-n8-p30` | 0.846 | 3.410 | 4.029 |
| `spec-mtpe-n2-p75` | 0.581 | 2.587 | 4.453 |
| `spec-mtpe-n4-p75` | 0.617 | 2.733 | 4.428 |
| `spec-mtpe-n8-p75` | 0.609 | 2.700 | 4.431 |

The line is through the two untruncated arms' rest, 7.823 + 1.088 x width ms;
widths outside 2 to 3 are outside the two points it rests on: depths 4 and 8
above, p_min 0.75 below. Every truncated arm spent 4.0 to 5.1 ms more for each
step whose target graph was rebuilt. That is a ratio, not a mechanism: a
rebuilt step carries all three candidate costs at once, and these logs cannot
separate them.

**What the build does.** At a274a3948 the CUDA backend keeps its captured
graphs in a map keyed by the address of the graph's first node
(`ggml/src/ggml-cuda/ggml-cuda.cu:3132-3134`, `877-902`). llama builds each
decode's graph into the same arena, created again on the same buffer
(`src/llama-graph.cpp:1621-1661`), in an order that does not depend on the
width, so a graph of another width should get the same first-node address and
the same key; the pilot below checks this. When llama can reuse the previous
graph (`src/llama-context.cpp:1836`, which needs the same token count,
`src/llama-graph.h:928-931`, and the same KV length,
`src/llama-graph.cpp:53-70`), the scheduler's graph keeps its `uid` and the
backend launches the captured graph without looking at it
(`ggml-cuda.cu:3143-3150`). When llama rebuilds it, the scheduler gives it a
new `uid` (`ggml/src/ggml-backend.cpp:2087`) and the backend compares every
node's properties, about 1 KB a node, with those of the last graph under the
key (`ggml-cuda.cu:3136-3176`): 6864 nodes in the target's graph. If any
differ, it runs that step eagerly and needs one more call with unchanged
properties before it captures again (`3549-3575`). The capturing call issues
every kernel launch as an eager one does, then updates or instantiates the
executables, one per 512 nodes (`3254-3279`, `3212-3250`). An untruncated
arm's width stays at its depth plus one except near a response's end, so its
target graph is launched; a truncated arm's width changes from step to step.
The target fuses its dense matrix products at width 1 only
(`ggml/src/ggml-cuda/fusion.cu:138`, `168`); its expert products fuse at
widths 2 and 3 too (`173`). So its cost need not be linear from width 1 to 2;
this is why the truncated arm here is p_min 0.3, nearly all of whose steps are
2 or 3 wide.

The MTP draft context has its own CUDA backend (`src/llama-context.cpp:450`)
and two graph results: the re-run of the head over the verified tokens marks
no output (`common/speculative.cpp:2157`) and uses one, the drafting passes
mark their token as output (`2278`) and use the other
(`src/llama-context.cpp:2972-2974`). Their keys differ. llama reuses only the
result it used last, so in every MTP arm the re-run and each step's first
drafting pass are rebuilt every step; a second drafting pass reuses the
first's graph. The drafting passes are always one token wide, so their
properties do not change and their graph stays captured, except when the draft
context's KV length crosses a multiple of 256 (`src/llama-kv-cache.cpp:1321`).
The re-run is as wide as the target's verification and changes with it.
Nothing waits for the re-run's GPU work until the next drafting pass reads its
own output, inside the drafting timer; what the rest of the step holds of the
re-run is mostly its host-side cost.

`GGML_CUDA_DISABLE_GRAPHS` turns the graphs off in the whole process, the draft
context included, when it is set to any value, 0 included
(`ggml/src/ggml-cuda/graph.cuh:66`); llama's graph reuse stays on.
`LLAMA_GRAPH_REUSE_DISABLE=1` makes llama rebuild every graph in every context
(`src/llama-context.cpp:377-383`), so the second drafting pass rebuilds too,
inside the drafting timer; the graphs stay on. `GGML_CUDA_GRAPH_DEBUG=1` logs
`CUDA graph warmup reset` when a key whose graph had been captured sees
changed properties, `CUDA graph warmup complete` when it captures again
(`ggml-cuda.cu:3555-3569`), and `CUDA graph update failed` when an executable
has to be instantiated again (`3238-3240`). These are debug lines, printed
only at log verbosity 5 or `-v` (`common/log.cpp:548-565`); the runs so far
used `-lv 4`. A reset is logged only for a key whose graph had been captured,
so a width that changed on every step would run every step eagerly and log
nothing. `LLAMA_TRACE=1` makes the server log each verified draft's size and
what was accepted of it (`tools/server/server-context.cpp:1594-1598`,
`4971-4972`); steps with no draft log nothing there (`4895`).

**Arms.** Ten arms, one Williams square of ten blocks, seed 20261214:
`baseline`, `spec-mtpe-n1`, `spec-mtpe-n2` and `spec-mtpe-n2-p30`, as in Phase
E, each also with `GGML_CUDA_DISABLE_GRAPHS=1` (`baseline-g0`,
`spec-mtpe-n1-g0`, `spec-mtpe-n2-g0`, `spec-mtpe-n2-p30-g0`); and
`spec-mtpe-n2` and `spec-mtpe-n2-p30` with `LLAMA_GRAPH_REUSE_DISABLE=1`
(`spec-mtpe-n2-r0`, `spec-mtpe-n2-p30-r0`). Each arm's flags are its base
arm's. The truncated arm is p_min 0.3 at depth 2: its mean width, 2.789, lies
between the untruncated arms' 2 and 3, and 0.037 of its draft calls drafted
nothing, against 0.380 at p_min 0.75, whose width-1 steps the line through
widths 2 and 3 would not describe. Everything else is Phase E's: thinking at
the template's default, 512 tokens, MT-Bench's 40 first turns, one request at
a time. Driver `bench/run_d.sh` with `D_RUN=f1`; report
`analysis/d_report.py`.

**Rules.** Phase D's "How every run works", "What counts", "Crashes" and
"Stopped runs" apply unchanged, with this phase's arms, as do Phase E's checks
of an MTP arm-run's `n_max`, `n_min`, `p_min` and `backend_sampling` and its
floor of 0.05 drafted tokens a step for a truncated arm-run. Both `baseline`
and `baseline-g0` are baselines for the crash rule. An arm-run counts only if
its argv has `-lv 4` and its record shows the environment its arm sets and no
other among the variables llama.cpp and ggml read:
`GGML_CUDA_DISABLE_GRAPHS=1` in the `-g0` arms only,
`LLAMA_GRAPH_REUSE_DISABLE=1` in the `-r0` arms only, and
`GGML_CUDA_GRAPH_DEBUG` and `LLAMA_TRACE` in none. A `-r0` arm-run counts only
if its log shows `graph reuse disabled` and `graphs reused = 0` after every
request; every other arm-run only if the count is above 0 after its last
request.

**Load pilot and positive control.** Before the run, the load pilot starts the
ten arms, each with `GGML_CUDA_GRAPH_DEBUG=1` and `LLAMA_TRACE=1` added to its
own environment and at log verbosity 5, and sends each two requests. It keeps
the server's counts per request (draft calls, drafts, drafted and accepted
tokens, `graphs reused`), the tokens each request generated, and the counts of
the debug lines above, none of which carries a time; it keeps the line that
carries `graphs reused` and drops the timings beside it. The GPU and host
samplers do not run. A pilot arm-run that crashes with an Xid 109 is run once
more; a second crash, or any other crash, fails the control.
`bench/f_control.py` then checks, over each arm's two requests, steps counted
as in Phase E (n - 1 - accepted):

- every arm with graphs on logs at least one `CUDA graph warmup complete`; every
  `-g0` arm logs none of the three graph lines nor `CUDA Graph id`;
- `spec-mtpe-n2-p30` and `spec-mtpe-n2-p30-r0` log `CUDA graph warmup reset`
  at least 0.15 times a step;
- `baseline`, `spec-mtpe-n1`, `spec-mtpe-n2` and `spec-mtpe-n2-r0` log it at
  most 0.10 times a step;
- each `-r0` arm's log shows `graph reuse disabled` and `graphs reused = 0`
  after every request.

The first check is the detector's own: a log that the debug lines do not reach
would pass the third and fail the first. An MTP arm has three graphs that can
reset: the target's, the head's re-run and its drafting pass, the last
whenever the draft context's KV length crosses a multiple of 256. On the
pilot's two prompts Phase E's `spec-mtpe-n2` rebuilt its target graph on 8 of
388 steps, 0.041 resets a step in the first two alone; 0.10 leaves room for
the third. `spec-mtpe-n2-p30` rebuilt its target graph on 0.295 of steps; a
reset is logged in the target and again in the re-run for each rebuilt step
that follows a reused one, 2 x 0.705 x 0.295 = 0.416 a step if the two kinds
of step came independently, and 0.15 allows reused runs more than twice as
long. `spec-mtpe-n2-r0` must stay at or below 0.10 as well: rebuilding a graph
whose width did not change must not reset it, or the `-r0` arms would change
more than the rebuild. Also described, not checked: `warmup complete`,
`update failed` and `disabling CUDA graphs` lines a step.

Phase F runs only if every check holds. If the debug lines do not reach the
log, the pilot is repaired and run again. If `spec-mtpe-n2-p30` logs fewer
resets than the threshold while the first check holds, widths of different
sizes do not share a captured graph as the source reading says, the
hypothesis is refuted before any timing, the counts are reported, and the run
does not take place under this text. If an untruncated arm, or
`spec-mtpe-n2-r0`, logs more than the limit, the arms meant to keep their
graphs do not, the contrasts below lose their meaning, and the run does not
take place either.

**Analysis.** Two contrasts in milliseconds a step. A request's rest of the
step is its `predicted_ms` less its drafting time (the log's `dur` for that
request, as `analysis/e_more.py` reads it), over its steps; its width is 1 +
drafted tokens over steps. A truncated request's excess is its rest less the
line through the rests, at their widths, of the two untruncated requests for
the same prompt in the same block and condition. A cell counts only if those
two untruncated requests' widths differ by at least 0.5 and every arm-run it
uses has statistics lines that pair with its requests.

- z_G, graphs: half of `spec-mtpe-n2-p30`'s excess over the line through
  `spec-mtpe-n1` and `spec-mtpe-n2`, less `spec-mtpe-n2-p30-g0`'s excess over
  the line through `spec-mtpe-n1-g0` and `spec-mtpe-n2-g0`. Above 0: switching
  the graphs off removes more than half of the excess.
- z_R, the rebuild: `spec-mtpe-n2-r0`'s rest less `spec-mtpe-n2`'s, less half
  of c for that block, c being `spec-mtpe-n2-p30`'s excess summed over the
  block's cells, each request's times its steps, divided by its rebuilt steps
  over the same requests (from `graphs reused`). Above 0: rebuilding the
  target graph, with nothing else changed, costs more than half of what a
  rebuilt step costs in this run.

Each per prompt over the blocks in which all its arms counted, then over
prompts, with Phase A's prompt and block terms and Welch-Satterthwaite degrees
of freedom, as Phase D's estimator treats a log ratio. One family, Bonferroni
over the two, 97.5 % intervals; each shown above 0, shown below 0, or neither.
A contrast needs four blocks in which all its arms counted (six arms for z_G,
four for z_R, whose c needs `spec-mtpe-n2-p30` and `spec-mtpe-n1`). A
prediction whose contrast involves a failing or crashing arm is not scored.

Why milliseconds and not a ratio of decode rates, as in every phase so far.
Switching the graphs off adds an eager cost to both arms of a ratio, which
moves the ratio towards 1 and an interaction of two ratios above 1 with no
reset cost at all; and the eager cost need not follow the width as the graphs'
cost does. Under the model below, the interaction (`spec-mtpe-n2-p30-g0` over
`spec-mtpe-n2-g0`) over (`spec-mtpe-n2-p30` over `spec-mtpe-n2`) is 1.075 to
1.112 with the resets carrying the time and 0.984 to 1.043 with llama's
rebuild carrying it. An excess drawn against a line within its own condition
holds neither effect, provided the cost is linear in the width from 2 to 3 in
each condition, and a width-1 step's cost lies on the line too or such steps
are few: in Phase E 0.037 of `spec-mtpe-n2-p30`'s draft calls drafted nothing,
and nearly all its other steps were 2 or 3 wide, the two widths the line rests
on. Precision: in Phase E `spec-mtpe-n2-p30`'s excess per prompt and block was
1.380 ms (97.5 %: 1.202 to 1.559), and `spec-mtpe-n2`'s rest less
`spec-mtpe-n1`'s 1.094 (1.043 to 1.145) (`analysis/f_precision.py`).

| z_G | z_R | reading |
|---|---|---|
| above 0 | below 0 | the backend's handling of a changed graph (the eager step, the capture, the update) carries most of the excess |
| below 0 | above 0 | llama's rebuild of the graph carries most of it |
| above 0 | above 0 | neither the backend's handling of a changed graph nor llama's rebuild carries most of it; how much the comparison carries is in the split described below |
| below 0 | below 0 | the model these readings rest on does not hold; not decided |
| any other | | not decided |

The first two rows follow from the model: graphs off removes the comparison
and the resets and keeps llama's rebuild, so z_G is above 0 when the rebuild is
under half of what a rebuilt step costs; the `-r0` arm pays the rebuild and the
comparison and no reset, so z_R is above 0 when those two are over half.

Described: every arm's decode-rate ratio to `baseline`, and for the `-g0` arms
to `baseline-g0` too; `baseline-g0`, `spec-mtpe-n1-g0` and `spec-mtpe-n2-g0`
against their graphs-on arms, what the graphs are worth here;
`spec-mtpe-n2-p30-g0` against `spec-mtpe-n2-g0`; the two rate-ratio
interactions, with graphs off and with reuse off; 95 % intervals. Phase E's
step accounting for every arm, with the rebuilt share from `graphs reused`;
from it the extra time a rebuilt step costs in this run, and its split: llama's
rebuild as `spec-mtpe-n2-p30-g0`'s excess over its rebuilt share, the rebuild
and the comparison as `spec-mtpe-n2-r0`'s rest less `spec-mtpe-n2`'s, the
resets as what remains; the slope of the graphs-off line against the
graphs-on line's. `spec-mtpe-n2-p30-r0`'s rest less `spec-mtpe-n2-p30`'s,
which the model puts at the share of steps `spec-mtpe-n2-p30` did not rebuild
times `spec-mtpe-n2-r0`'s increase: a truncated arm already pays the rebuild on
its rebuilt steps, and reuse off should add no reset. Whether each `-g0` arm's
responses are the same tokens as its graphs-on arm's. Crashes by arm, and
whether the `-g0` arms crashed less often.

**Decision.** None for later phases' settings: depth 1 without truncation
stays. The reading goes into Phase E's description, as an addendum to "Where
the time went" that cites this phase, and says which of these would have to
change before truncation is tested again: the backend's handling of a graph
whose shape changed, llama's rebuild, or neither. Whether a later phase tests
truncation on another build is not decided here.

**Predictions.** From `analysis/f_predictions.py` (output
`analysis/f_predictions_e1_20261207_065552.md`), a model on Phase E's step
accounting for `spec-mtpe-n2` and `spec-mtpe-n2-p30`. It splits the 5.066 ms a
rebuilt step cost into llama's rebuild, the comparison and the resets; lets
the eager cost of a step, how it follows the width, and the eager cost of a
head pass range; holds tokens a step fixed; and pools over steps. The script
states every assumption. With the resets carrying the time, and llama's
rebuild at 0.25 to 1.0 ms and the comparison at 0 to 0.5 ms a rebuilt step,
which are guesses for building, splitting and allocating a 6864-node graph and
comparing about 7 MB of node properties on this CPU, not measurements:

1. z_G is shown above 0 (model 0.453 to 0.675 ms), and
   `spec-mtpe-n2-p30-g0`'s excess is at most 0.5 ms (point estimate; model
   0.074 to 0.295), against 1.380 in Phase E.
2. z_R is shown below 0 (model -2.283 to -1.033 ms), and `spec-mtpe-n2-r0`'s
   rest exceeds `spec-mtpe-n2`'s by at most 1.5 ms (point estimate; model
   0.250 to 1.500).
3. `spec-mtpe-n2-g0` runs at no less than 0.70 of `spec-mtpe-n2` (decode-rate
   ratio, point estimate). If every rebuilt step runs eagerly, the eager cost
   of a step is at most the 5.066 ms a rebuilt step costs; with a head pass
   costing up to 0.15 ms more, the ratio is at least 0.705. A larger loss would
   mean the graphs are worth more than a rebuilt step costs, so that rebuilt
   steps do not all run eagerly.

Under the other readings the model gives: llama's rebuild carrying the time,
z_G -0.748 to -0.601 ms and z_R 2.533; the comparison carrying it, z_G 0.601
to 0.675 and z_R 2.533.

Described, from the same script and not tested here: with the excess set to
zero, pooled over steps, `spec-mtpe-n2-p30` would have run at 1.0299 of
`spec-mtpe-n1` instead of 0.9204, where Phase E's model had put it at 1.045 to
1.075, and `spec-mtpe-n2-p75` at 0.9488 instead of 0.7722.

**Not in this phase.** p_min 0.75 and other values of p_min, depths 4 and 8;
requests in flight, where the verification width also changes as slots join
and leave; thinking off; a build that keeps a captured graph per width, or any
other change to the source; `GGML_CUDA_GRAPH_CHUNK_SIZE`; a profiler. The
draft context rebuilds its re-run and its first drafting pass every step in
every MTP arm; that cost is inside the line, and this phase does not measure
it.

**Cost.** The pilot, ten arm-runs of two requests, about 10 to 15 minutes
(Phase E's eight took 6). The run, ten arms in ten blocks: Phase E's took 4 h
56 min with retries, and the four `-g0` arms will take longer a request; about
5 to 6.5 h. In Phases A, D and E, 18 to 26 % of arm-runs crashed with an Xid
109, baselines among them, concentrated on a few prompts; with two baselines
the crash rule's exemption is expected to apply. A prediction whose contrast
involves a crashing arm is not scored.

### Phase F results, 2026-12-07

Run `results/f1_20261207_163236`, on main at 70706dc, 16:32 to 21:36, after
the load pilot `results/pilot/fload_20261207_162449` on the same commit, 16:24
to 16:31 (`results/chain_f_20261207/`). Report:
`analysis/d_report_f1_20261207_163236.md`. The run wrote `RUN_COMPLETE`.

The positive control passed (`results/chain_f_20261207/f_control.txt`). No
pilot arm-run crashed. `spec-mtpe-n2-p30` and `spec-mtpe-n2-p30-r0` logged
0.2887 warmup resets a step, `baseline`, `spec-mtpe-n1`, `spec-mtpe-n2` and
`spec-mtpe-n2-r0` 0.0064 to 0.0361, the `-g0` arms no graph line at all, and
the `-r0` arms `graph reuse disabled` and `graphs reused = 0` after every
request. The registration took fewer than 0.15 a step as the sign that graphs
of different widths do not share a captured graph. Also counted: `CUDA graph
update failed`, an executable instantiated again, 0.6772 times a step in the
two truncated arms, against 0.1005 to 0.1134 in the untruncated ones and
0.0381 in `baseline`.

**No registered verdict.** Seven of the eight speculative arms are crashing
under the crash rule, so neither contrast is judged, no prediction is scored
and the reading is not decided. 48 of the 134 arm-runs crashed, each with an
Xid 109 against its server (`analysis/crash_summary_20261207.md`): 48 of the
speculative arms' 114 attempts and none of the baselines' 20. The registration
expected the crash rule's exemption to apply with two baselines; with no Xid
109 against a baseline it did not, and every speculative arm but
`spec-mtpe-n2` crashed in two or more blocks: crashing, cause not separable
from the host. z_G could not have been judged even without the crash rule: its
six arms counted together in only two blocks, against the four registered. 86
of the square's 100 arm-runs counted. 23 of the 48 crashes came at
mt105_reasoning. The share of arm-runs that crashed, 0.36, is above every
earlier run's 0.18 to 0.26. Depth 1 without truncation stays, as registered;
what would have to change before truncation is tested again is not decided.

Described, as registered, over the blocks in which each arm counted. Every arm
below except `baseline`, `baseline-g0` and `spec-mtpe-n2` is crashing, and none
of this is a verdict:

- **What the graphs are worth.** With the graphs off, `baseline` ran at 0.8134
  of its rate (95 %: 0.8121 to 0.8147), `spec-mtpe-n1` at 0.8287 and
  `spec-mtpe-n2` at 0.8460. Responses were the same text and length with the
  graphs off in 398 of 400 baseline requests, and in 275 of 280, 199 of 200
  and 308 of 320 for depth 1, depth 2 and depth 2 at p_min 0.3.
- **The excess with the graphs off.** Over the line through the untruncated
  arms in the same condition, `spec-mtpe-n2-p30`'s rest was 1.463 ms above
  with the graphs on (Phase E: 1.497) and 0.429 ms with them off. With the
  graphs off, `spec-mtpe-n2-p30` ran at 0.9776 of `spec-mtpe-n2`; the rate
  interaction, graphs off against on, was 1.0753 (95 %: 1.0649 to 1.0859), at
  the lower end of the 1.075 to 1.112 the model gave for the resets carrying
  the time, with an interval reaching below it, and above the 0.984 to 1.043
  it gave for llama's rebuild.
- **The contrasts' estimates.** z_G was 0.271 ms (97.5 %: 0.231 to 0.311) over
  its two blocks, an interval that holds almost no block term, and z_R -0.580
  ms (-0.676 to -0.485) over seven. Their signs are those of the reading
  table's first row, but neither lies in the range the model gave for any
  reading (the resets: z_G 0.453 to 0.675, z_R -2.283 to -1.033); both lie
  nearer 0.
- **What a rebuilt step costs, and its split.** `spec-mtpe-n2-p30`'s excess
  over its rebuilt share, 1.463 / 0.295 = 4.951 ms (Phase E: 5.066). Split as
  registered: llama's rebuild 1.460 ms (`spec-mtpe-n2-p30-g0`'s excess over
  its rebuilt share), the rebuild and the comparison 1.909 ms
  (`spec-mtpe-n2-r0`'s rest less `spec-mtpe-n2`'s), and 3.042 ms that remains,
  which the split assigns to the resets; it was not measured on its own. The
  first two rest on different blocks, so their difference, about 0.45 ms, is
  not a measurement of the comparison either. `spec-mtpe-n2-p30-r0`'s rest
  exceeded `spec-mtpe-n2-p30`'s by 1.405 ms, where the model put 1.345.
- **Against the model.** Its guess for llama's rebuild, 0.25 to 1.0 ms a
  rebuilt step, was low: 1.460. The rebuild and the comparison together came
  to 1.908 over z_R's cells, above the 0.250 to 1.500 the model gave for it.
- **Crashes with the graphs off.** The `-g0` arms crashed in 22 of 55 attempts
  and their graphs-on arms in 13 of 50; by pair, depth 1 7 of 16 against 4 of
  12, depth 2 10 of 15 against 1 of 11, depth 2 at p_min 0.3 5 of 14 against 8
  of 17.

**Activity on the host.** `HOST_ACTIVITY.txt` found none of the processes it
looks for outside the driver's tree, at the start or the end. Two Claude Code
processes were running at both snapshots: the session that started the chain,
which read the chain's log twice during the run, at 16:34 and 21:14, and did
nothing else on the host, and an interactive session of another project, whose
activity was not recorded. The journal records ten SSH sessions of the owner's
account from two other machines on the tailnet during the run, from 16:34:05
to 21:24:52, the longest 21:14:20 to 21:24:52; what they ran is not recorded.
Two Xid 109s came 21 and 17 s after two of these sessions ended (16:36:09,
20:26:50) and two while the two longest, which overlapped, were open
(21:16:18, 21:22:02); with 48 crashes in five hours, about one every six
minutes, nothing here shows a connection either way. The system's apt-daily
job ran at 17:49:50 and the temporary-files cleanup at 19:11:38
(`results/chain_f_20261207/timers_end.txt`). The card ran with the clock
offsets throughout, as in every phase, and all of this is one build.

## Phase G: MTP speculative decoding at long context

Registered 2026-12-08, after Phase F's results and the Xid 109 replay
(`docs/xid_findings.md`), and before any Phase G data: no Phase G run, smoke
test or pilot had taken place when this was first committed, and no Phase G
prompt had been sent to a server. The prompts were built before this text
(`bench/g_prompts.py`, merged from 3ebbef0); the build reads the model's
tokenizer from the GGUF and loads no weights. The harness is written after
this text; what it must do is listed in `bench/G_HARNESS.md`. Any later
revision is listed at the end of this section with what had run by then.
Every planning figure below is printed by `analysis/g_predictions.py`, whose
output is `analysis/g_predictions_output.md`; the other numbers are cited
where they appear.

**Question.** Phase A measured MTP on MT-Bench first turns of 47 to 392 prompt
tokens (`task.n_tokens` in its server logs): decode ran 1.3058 times as fast
as without speculation at depth 1 and 1.3536 at depth 2. Phase B measured
decode without speculation with up to 131,072 tokens in the cache. Nothing in
this repository has measured the two together. For one request at a time with
thinking on, this phase asks whether MTP's decode gain at depths 1 and 2
changes with the length of the prompt. Each of eight documents is cut to about
1K, 16K, 64K and 130K tokens, every cut ending in the same final passage and
followed by the same question about it. For an arm, document and block, d(L)
is the log of MTP's decode rate over no speculation's at length L; the
registered contrast is the interaction e(L) = d(L) - d(1K), the change in the
gain from 1K to L. The second question is where the step's time goes as the
context grows. Later phases' setting for requests of 65,536 tokens or more is
decided from the answer.

**What earlier phases show.** In Phase A an MTP step gave 1.80 tokens at depth
1 and 2.16 at depth 2 and cost 1.380 and 1.600 plain-token times
(`analysis/a_more_a_20261205_144004.md`). In Phase E a plain token took 7.872
ms; a depth-1 step 10.942 ms, 0.944 of it drafting, and a depth-2 step 12.838
ms, 1.754 of it drafting (`analysis/e_more_e1_20261207_065552.md`). In Phase B
f16 tg128 kept 0.8032 of its depth-0 rate at 131,072, so a plain token gains
about 1.8 ms there; llama-bench filled that cache with random token ids
(`tools/llama-bench/llama-bench.cpp:2152-2154`), not text. The qwen3.8
repository measured MTP depth 2 on its dense hybrid Qwen3.8-27B from 8,192 to
98,304 tokens of public-domain filler with an unrelated question: the speedup
over no speculation stayed flat, +54.6 % to +53.4 %, and tokens a step went
from 2.178 to 2.239 (`analysis/phase_l_ladder.txt` there, at 705dc22). Its
H5a had predicted the speedup to widen, because a verification step reads the
cache once for all its tokens. Phases A, B and E ran with the card's clock
offsets applied; this phase runs without them (below).

**What the build does at long context.** Read from source at a274a3948.

- The MTP draft context gets the target's `n_ctx`
  (`common/speculative.cpp:3250-3251`) and the `-ctkd`/`-ctvd` cache types
  (`3189-3190`). For qwen4exp it holds the MTP block alone, its attention and
  its indexer (`src/llama-model.cpp:3460-3466`): Phase A's log shows 16,384
  cells, one layer, 32 MiB of f16 K/V and 8 MiB of indexer keys.
- The MTP block is a sparse (QSA) layer like the target's ten attention
  layers: the GGUF's `compress_ratios` has 41 entries, the last 4, and
  `blk.40` carries indexer tensors. Every QSA pass scores all pooled blocks of
  the cache with the indexer, takes the top 512 blocks for each query and
  gathers about 2,051 cells for it (`src/models/qwen4exp.cpp:804`, `882`,
  `886`, `898`). The selection is per query token.
- At depth N a step makes N passes of the MTP block, one token each, over its
  whole cache; one target pass verifying N + 1 tokens; and one more pass of the
  MTP block over those N + 1 tokens (`common/speculative.cpp:2245`, `2307`,
  `2098-2190`; the server calls it at `tools/server/server-context.cpp:4733`,
  untimed). A plain token is one target pass of one token.
- The QSA inputs `pool_cells`, `pool_idxs` and `pool_mask` live in host
  buffers, are filled on the CPU for every pass and grow with the number of
  pooled blocks (`src/models/qwen4exp.cpp:786-792`,
  `src/llama-memory-hybrid-idx.cpp:750-756`), a quarter of the cached cells.
- The sparse gather needs at least 4,102 cached cells for one query, 8,204 for
  two (depth 1's verification) and 12,306 for three (depth 2's)
  (`ggml/src/ggml-cuda/fattn.cu:217-223`, with `ncols2` 8 for this model's
  grouping, inferred and not traced). The 1K level runs the dense kernels;
  16K and above run the sparse ones at every width here.
- Nothing is copied per step: the target rolls back with `rs_replay`
  (`tools/server/server-context.cpp:3934-3941`). If the draft context missed
  prompt positions, the drafter logs `Drafts may degrade`
  (`common/speculative.cpp:2086-2095`).
- A prompt is processed in batches that end at the user message's start, every
  2,048 tokens, and 4 + n_ubatch and 4 tokens before the prompt's end, 516
  and 4 at the default n_ubatch of 512
  (`tools/server/server-context.cpp:4438-4511`); `llama_decode` cuts each
  batch into consecutive pieces of at most n_ubatch
  (`src/llama-memory-hybrid-idx.cpp:97`). With the system prompt every phase
  uses, the user message starts at token 24 in all 32 prompts (the manifest's
  `user_start`). The server logs each batch's start (`cached n_tokens = ...`,
  `4329`) and makes context checkpoints, host copies of the recurrent state,
  at 24 and at the two offsets before the end.

Three ways the context cost of a plain token, x'(L), can carry over to an MTP
step bound what to expect (`analysis/g_predictions_output.md`):

| model | what grows with L | context cost of a step, in plain-token context costs |
|---|---|---|
| M1 shared | per layer on the device, one read shared by the queries of a pass | (11 + N)/10 |
| M2 per query | per layer and per query on the device | (11(N+1) + N)/10 |
| M3 per pass | per pass on the host (the QSA inputs) | N + 2 |

M1 is qwen3.8's H5a: verification amortises the cache read and the gain grows.
The source above points to M2 and M3. The run tells them apart (Analysis).

**The Xid 109 hang, and stock clocks for the whole phase.** Phases A and D to
F ran with the clock offsets this host applies at boot (+100 MHz graphics,
+800 MT/s memory transfer rate, `gpu-overclock.service`; "Erratum: the card
ran with clock offsets in every phase") and at the default `-ub` (512), and
their crashes have one signature: an Xid 109 against the server at the start
of a prefill. Phase F was left without a verdict by them. The prefill-only
replay of 2026-12-07 (`docs/xid_findings.md`) reproduced the hang with the
baseline's server alone: at the default `-ub`, 43 of 967 prefills failed,
every one an Xid 109 (Info 0xc003) against its server, at main chunks of 150
to 340 tokens. Run with `CUDA_LAUNCH_BLOCKING=1`, every failure was reported
at `launch_mul_mat_q` (`mmq.cuh:1600`): the quantized matrix product, MMQ.
With `-ub 128`, 3 of 6129 prefills failed. On 2026-12-08 the replay alternated
the offsets as booted with both at 0 (`docs/xid_findings.md`, "The clock
offsets, 2026-12-08"): as booted 44 of 821 prefills failed, with both at 0
none of 9,147 (exact 95 % upper bound 0.0004 a request), although the zeroed
card ran hotter. The two offsets were set to 0 together, so which one matters
is not known. **By the owner's decision after that session, every arm of this
phase, the baseline included, and its load pilot run with both offsets at 0,
the card's stock clocks, and at the default `-ub`.** This replaces the first
plan of this registration, `-ub 128` with the offsets as booted (revision at
the end of this section).

What that evidence does not cover: the zeroed slices sent the baseline's
server prompts of at most 392 tokens, whose largest piece held 364, and no
replay, with or without the offsets, sent a piece above 420 tokens; every
prompt here passes pieces of 512, one in each prompt at 1,024 and 253 in each
at the top level (`analysis/g_predictions_output.md`). None in 9,147 bounds
the rate for short prompts at stock clocks; it does not show that the hang
cannot occur there, and no rate for this phase's prompts is derived from it.
Phase B's llama-bench fills, with the offsets, did pass pieces of 512: 3 of 63
attempts failed, one with an Xid 109 caught in `launch_mul_mat_q` and two with
faults of another kind, Xid 13 with 31 or 43, which no replay produced;
nothing is known of either at stock clocks. The crash classes, the crash rule
and the resume rule below, but for its crash gate (Clock state), therefore
stay as they were written when this phase was to run with the offsets.

At the default `-ub` a prompt's batches end at token 24, every 2,048 tokens
after it, and 516 and 4 tokens before the prompt's end, and each is cut into
pieces of at most 512: over the 32 prompts the pieces other than 512 hold 4,
24, 64 and 358 to 483 tokens, none in 150 to 340 (`bench/g_prompts.py` kept
every partial piece out of 160 to 230 for this `-ub`;
`analysis/g_predictions_output.md`). This is read from the source: the longest
prompt in this repository's server logs has 448 tokens, too short to show the
split at n - 516 or a 2,048-token batch, so the load pilot checks them.

**Clock state.** `bench/run_d.sh` zeroes the offsets for the load pilot
(`D_PILOT=load-g1`) and for the run (`D_RUN=g1`: the square and both retry
rounds, one driver invocation) with the procedure of `bench/run_replay.sh
--zero-offsets` (merged in PR #29; `docs/xid_replay.md`, "Zeroed clock
offsets"). Before anything changes, `nvidia-settings` must read both offsets
as 100 and 800, and `bench/gpu_state.sh --expect` must pass. The driver then
sets both to 0, reads them back as 0 and 0, records the maximum clocks
`nvidia-smi` reports (2,130 and 9,751 MHz on 2026-12-08; each run records its
own) and runs `bench/gpu_state.sh --expect-zeroed` against them. From then on
every check of the card, the crash gate after every crash and the check at the
end included, is that zeroed check. On every way out but SIGKILL its EXIT trap
pauses the runner and its server where they are (SIGSTOP), sets 100 and 800,
reads them back (up to three tries) and runs `bench/gpu_state.sh --expect`,
and only then ends the runner and the server; if that fails it writes
`OFFSETS_NOT_RESTORED` with the command to run by hand, removes `RUN_COMPLETE`
and exits 3. The host's boot
configuration is not changed: a restart of `gpu-overclock.service` during the
run applies +100, +800 and 450 W again; the next zeroed check, which may come
only at the next crash or when the runner invocation ends (the square's lasts
hours), fails and the run stops without verdicts (Phase D's "Stopped runs"),
the requests sent between the restart and that check having run with the
offsets; the restore's `--expect` then fails on the 450 W limit, so the driver
writes `OFFSETS_NOT_RESTORED`, and the limit is set back to 420 W by hand. A
reboot ends the run with its driver and brings back the same state, which the
next driver's preflight refuses until the limit is 420 W again. A driver
killed outright leaves the offsets at 0 until they are restored by hand, and
the next driver refuses to start until then; the runner checks before each
request that its driver is alive and stops if not, so it does not go on at 0
alone.

Every earlier phase ran with the offsets, so this phase's absolute rates and
times are not comparable with theirs; its results describe the card at stock
clocks. This departs, by the owner's decision of 2026-12-08, from two rules of
the erratum ("Erratum: the card ran with clock offsets in every phase", "What
follows"): that the offsets stay as they are on this host, and that every
later phase runs in the state the earlier phases ran in and refuses any other.
Its registered contrasts are taken within the phase, between arms run in the
same state and block. The figures it borrows from Phases A, B and E were
measured with the offsets. Their ratios (tokens a step, step costs in
plain-token times, Phase B's retention, MTP's prompt-time factor) are assumed
to carry over to stock clocks; the erratum takes about 3 % as a bound on the
change of each depth's ratio to no speculation, and a change shared by all
levels cancels in e and in the step cost's change. That bound transports
another model's elasticities, measured at other depths and over a lower clock
range, to Phase A's short prompts; a change that differs by level, as long
contexts lean more on memory bandwidth, does not cancel, and its size is not
known. The absolute figures (Phase A's rate, Phase B's pp512 rates) enter only
the cost, the hang limits and the reason given against a 300 s window
(Sensitivity analyses), and the load pilot measures the prompt times from
which both are updated.

**Arms.** Three arms, `baseline`, `spec-mtpe-n1` and `spec-mtpe-n2`, with
Phase E's flags; two 3 x 3 Williams squares, the second the first with each
row reversed, six blocks, row order shuffled with seed 20261215; every ordered
pair of arms is adjacent twice. Every arm's server has Phase A's argv with `-c
131072 -ctk f16 -ctv f16` in place of `-c 16384 -ctk q8_0 -ctv q8_0`, `-ctkd
f16 -ctvd f16` as before, and no `-ub` or `-b`, as in every phase. One context
serves every level, so the arms of a level differ only in speculation and the
levels only in the prompt. f16 because Phase B found it 1.6784 times as fast
as q8_0 in tg128 at 131,072 and the sparse path is f16's; it is used at the 1K
level too, so the K/V type does not change with the level. There is no second
baseline: the interaction is taken within one baseline arm-run and one MTP
arm-run in each block, so an offset shared by an arm-run's requests cancels,
and A, D1 and E found their two baselines at 0.9999, 0.9993 and 0.9997 of each
other. A split-half placebo on the baseline's blocks (Analysis) is the
known-negative check for the interaction e in its place; it compares blocks,
not two arm-runs of one block, so d, the decision's contrast, has no
known-negative in this run beyond those three earlier figures. Driver
`bench/run_d.sh` with `D_RUN=g1`; report `analysis/g_report.py`.

**Material.** Eight documents, real text rather than repeated filler, pinned in
`bench/g_sources.json` and built by `bench/g_prompts.py`; the 32 prompts
(6.5 MB) are not committed, their manifest is:
`bench/g_prompts_manifest.json`, sha256
`cc152802026602ead73b0b80b6c77d88157768287d64a9e5488436e77368824d`, which
gives every prompt file's sha256 and token counts. `python3 bench/g_prompts.py
check` rebuilds them and compares byte for byte.

- b1 to b4, four novels from Project Gutenberg, each pinned by ebook number
  and the sha256 of the fetched file, header, footer and licence removed:
  *The Way We Live Now* (Trollope, 5231), *Armadale* (Collins, 1895),
  *Daniel Deronda* (Eliot, 7469), *Our Mutual Friend* (Dickens, 883).
- c1 to c4, concatenations of llama.cpp source files at a274a3948 (MIT), each
  file pinned by blob id and sha256 and preceded by a line naming it:
  `code-ggml-cuda`, `code-llama-context`, `code-llama-server` and
  `code-common-speculative` in `bench/g_sources.json`.

Each document ends with a fixed final passage of 591 to 658 tokens (paragraphs
of the novel; one function, for code) and carries one question about that
passage, pinned with its answer in `bench/g_sources.json`. A level's text is
the longest stretch ending with the passage that starts at a paragraph (books)
or a non-blank line (code) and fits the level with the chat template applied;
the passage, the question and everything after the cut are the same bytes and
tokens at every level, and only the text before them grows. Tokens are counted
by a port of llama.cpp's tokenizer for this model, checked against the
server's `task.n_tokens` and batch starts on 7193 MT-Bench requests of runs e1
and d2 and against llama.cpp's own tokenizer, id for id, on all 64 rendered
prompts (3ebbef0's message).

**Prompts.** System: "You are a helpful assistant." (Phase A's). User:
"Below is an excerpt from a longer text. Read it, then answer the question
that follows it.", a blank line, the excerpt, a blank line, and "Question: "
with the document's question. Levels, as nominal prompt tokens: 1,024,
16,384, 65,536 and 130,048, the last 1,024 under `-c`, so a 512-token decode
ends at most at 130,559 of 131,072 cells. Realised counts with thinking on:
902 to 1,023 at the first level, 15,964 to 16,380, 65,410 to 65,534, and
129,957 to 130,047; a level is a category in the analysis, and its mean
count is what the predictions use. The memory fallback below lowers the top
level to 121,856 or 113,664 with `-c`; their prompts are built by the same
script with that length added, which leaves the other 24 prompts unchanged,
and the new manifest's sha256 goes into the fallback's addendum, with the
commit that adds the length to `bench/g_prompts.py`'s `LENGTHS` and lets
`analysis/g_predictions.py` take the top level from the manifest (both are
written for 130,048 today).

Every arm-run sends 32 requests after Phase A's warm-up, document by document
in the order b1 c1 b2 c2 b3 c3 b4 c4, each document's four levels in the
order of a row of the 4 x 4 Williams square over the levels (the runner's
construction): rows 0, 2, 1, 3, 2, 0, 3 and 1. Within each genre every level
holds each position once, and every ordered pair of levels is adjacent twice
within a document. Requests are Phase A's: temperature 0, seed 42,
`max_tokens` 512, no `logprobs`, `cache_prompt` false with
`--no-cache-prompt -cram 0`, thinking at the template's default (effort
"high"), one at a time.

**Rules.** Phase D's "How every run works" and "Stopped runs" apply with this
phase's arms and the changes below. Its "What counts" applies per request, not
per arm-run: the sentence that an arm-run counts when it answered all its
prompts does not apply here, and neither does its rerun of an arm-run whose
acceptance collapsed. In "Stopped runs", the stop when half or more of the
square's first arm-runs do not count applies per request: the run stops when,
of the square's requests whose first attempt was answered, half or more do not
count on that attempt for one reason, other than a crash, that an answered
first attempt in every baseline arm also shows. A crashed first attempt, its
retry, and a request the square never sent are outside this count. Its
"Crashes" is replaced by the resume, hang and crash rules below. Phase E's
checks of an MTP arm-run's `n_max=<depth>, n_min=1, p_min=0.00` and
`backend_sampling=1` apply to every server an arm-run starts.

- A request counts if its `timings.prompt_n` and `usage.prompt_tokens` equal
  the manifest's count with thinking on (a reused prefix would show as
  fewer); its server's log shows `n_ubatch = 512` and `n_ctx_seq` equal to
  `-c` for the target and, in an MTP arm, the draft context, and `K (f16)`
  for the target's K/V and indexer; and no `Drafts may degrade` line falls
  inside it. An MTP request whose acceptance is below 0.01 counts and is
  reported, as in D3: a collapse with long prompts (#27572) is one of the
  things measured.
- A (document, level) cell is left out of every comparison if any counted
  request in it failed the 32-token or ending rule (at least 32 tokens
  generated and an end by length or stop; Phase A as revised). That rule does
  not decide whether a request counts, and a request that fails it is not sent
  again: the request counts if it meets the other conditions, and its
  (document, level) cell is left out of every comparison, in every arm and
  block, the placebo included. A cell left out at 1,024 takes its document
  out of every comparison that uses 1,024. A comparison at a level
  needs, for each document kept, four blocks in which every request it uses
  counted; a level with more than two of eight documents left out or short of
  blocks is not judged for that comparison.
- **Resume.** A crash ends the request it hit, not the arm-run. A crash is a
  server that dies, fails a request (HTTP error, unreadable response) or its
  warm-up, or is not ready within 300 s. The runner stops the server, runs the
  crash gate, `bench/gpu_state.sh --expect-zeroed` against the clocks recorded
  at the zeroing (Clock state; a failure stops the run, as now), starts a new
  server with the same argv, warms it up, and sends the crashed request again.
  A request gets at most two attempts in a runner invocation; after its second
  crash it is left for the retry rounds and the arm-run continues with the
  next request on a new server. An arm-run ends in an invocation after its
  fifth crash there, its unsent requests left for the retry rounds, and the
  invocation goes on with the next arm-run: the square is one runner
  invocation (`bench/run_d.sh`'s `run_square sq1`), so a limit per invocation
  would end the whole square. Each row records its server instance (1 for the
  first server of its arm-run in that invocation), the attempt, and the
  seconds since that server was ready. Two retry rounds follow the square,
  each one runner invocation per (arm, block) holding only that arm-run's
  missing requests in their registered order, under the same rule; a cell
  missing after the second is missing. A request is missing, for the retry
  rounds, when none of its attempts so far has counted: its attempts
  crashed, or it was answered and did not count. The second round sends only
  what is still missing after the first. The per-request stop of "Stopped
  runs" is checked by `analysis/g_report.py --retries` before each round;
  when it applies, the driver stops the run, writes `STOPPED.txt`, and no
  verdicts are computed.
- **Hang.** A request unanswered within its limit while its server is alive is
  a hang: 120 s at 1,024 and 16,384, 180 s at 65,536, 300 s at the top level,
  6.6 to 22.9 times the slowest expected request at Phase B's pp512 rates,
  which were measured with the offsets. If the load pilot's longest prompt
  time at a level exceeds a third of its limit, that level's limit becomes
  three times the sum of that prompt time and 1.5 times a baseline decode of
  512 tokens there, rounded up to a minute (`analysis/g_predictions.py --pp`),
  written in the pilot's addendum before the run. An Xid 109 ends the server's
  context and the server aborts, in the replay, with the offsets, about 3 to
  10 s after the hang began (`docs/xid_findings.md`), so it is a crash, not a
  hang. On a hang the runner kills the server, runs the clock check, writes
  `HANG.json` and exits; the driver stops the run, which gets no verdicts. It
  is run once more from the start, with the same seed, once the kernel log and
  the card's state have been read; if that run hangs too, the phase reports
  what both hold and decides nothing.
- **What a crash was.** Every crashed attempt gets one class, from the kernel
  log's Xid lines while its server ran (those naming its pid, and any naming
  no pid) and from its server's log:
  - **P, the documented hang**: an Xid 109 and no other Xid against the
    server, and no `created context checkpoint` line with `n_tokens = n - 4`
    for the request. That is the replay's signature: a hang in prefill, which
    the baseline's server showed alone in the replay, with the offsets. The
    server writes that line after reading the state of both contexts, which
    waits for each to finish (`tools/server/server-context.cpp:2766-2777`,
    `common/common.cpp:2454-2488`, `src/llama-context.cpp:5079-5082`), so by
    then every batch up to n - 4 has run; after it only the prompt's last 4
    tokens and steps of one to three tokens remain. It is written at every
    prompt's end whatever the checkpoint spacing (`near_prompt_end`,
    `server-context.cpp:4511, 4557`) and logged at trace level, which `-lv 4`
    prints. In runs a, d2 and e1 it is missing from exactly as many requests
    as crashed (9, 21 and 22) and present in every other, with and without
    speculation.
  - **D, a hang after n - 4**: an Xid 109 and no other Xid, with that
    line. No phase so far has had one. The `n_gen =` line does not mark
    decoding: it is printed once 100 tokens are out and 3 s have passed
    since the first (`server-context.cpp:750-768, 4863-4866`). In runs a
    and e1, over responses of 512 tokens, it first appears at 378 to 390
    tokens without speculation and at 438 to 510 in the untruncated depth-1
    and depth-2 arms, and not at all in 208 of those arms' 823.
  - **O, anything else**: any other Xid, alone or beside an Xid 109; a CUDA
    error, abort or signal without an Xid; an HTTP error from a live server;
    a server not ready within 300 s with no Xid 109.

  Every crash is recorded with its arm, block, document, level, attempt,
  server instance, class, error, the kernel's Xid lines against its server,
  the seconds from the request's start, and where its server log puts it:
  after n - 4 if the n - 4 checkpoint line exists, in prefill otherwise.
  An abort can lose the last lines, which moves a crash towards prefill; as
  a cross-check the report gives the seconds from the request's start less
  the longest `prompt_ms` of the same document, level and arm in other
  blocks, and notes that the 3 to 10 s between a hang and the abort can
  make that difference positive for a prefill hang, and at 1,024, where a
  prompt takes under a second, always do.
- **Crash rule.** P crashes count against no arm, in any number: they have the
  signature of the hang the replay documented with the offsets, are resumed
  like every crash, and cost time and, through missing cells, judged levels,
  never an arm's verdict. D and O crashes are an arm's own. An MTP arm is
  failing if, over the run (the square and both retry rounds, all levels), its
  D and O crashes against the baseline's give a one-sided exact binomial p
  below 0.05: the arm's share of the two arms' D and O crashes, tested against
  its share of the prompt tokens the two arms sent over all their attempts.
  Retries gather at the top level, so a share of attempts would understate an
  arm's exposure. A crashed attempt counts its whole prompt; a crash before
  the attempt's request was sent (a warm-up that failed, a server not ready)
  counts no tokens. A failing arm's comparisons are not judged at any level
  and its predictions are not scored. With equal shares this makes an arm
  failing at 5 own crashes against none, 7 against 1, 9 against 2; with no
  baseline crash it can still fire, and it fires by chance in at most 0.05 of
  runs for each MTP arm when both arms crash at the same rate (0.028 if faults
  without an Xid 109 came at Phase B's rate, 6.52 an arm over the run), and
  for either of the two in at most 0.10. A crash whose kernel log could not be
  read is classed O in an MTP arm and left out of the baseline's count, which
  can only make an MTP arm more likely to fail. An own-cause rate of 0.03 a
  request above the host's is caught with probability 0.682 when the host adds
  none and 0.301 when it adds faults at Phase B's rate
  (`analysis/g_predictions_output.md`). Phase B's rate was measured with the
  clock offsets and is a scenario here: no rate of such faults at stock clocks
  is known. The baseline cannot fail this rule; its D and O crashes are its
  comparison. Why not Phase D's rule: in Phase F an Xid 109 counted against an
  arm unless a baseline of the run had one, and with 48 crashes in the
  speculative arms' 114 attempts and none in the baselines' 20, seven of eight
  arms were crashing and the phase had no verdict, from the hang the replay
  then reproduced with the baseline's server alone. Here no exemption waits on
  a baseline crash, and a speculative arm that crashes for a reason of its own
  (a fault other than the hang, or a hang after n - 4) is still compared with
  the baseline. Described beside the verdicts, not judged: each MTP arm's P
  crashes against the baseline's, by level and pooled, with the same exact
  test, weighted by prompt tokens sent; MTP also runs its head over the prompt
  and processes it 1.09 to 1.10 times as long in Phase A, so its prefill is
  not the baseline's exposure.

No verdict is computed from a run without `RUN_COMPLETE`, a pilot, a manifest
(of the square, a retry or the prompts) that differs from the registered one,
a prompt file whose sha256 differs from the manifest, or a run in which the
placebo below fails.

**Load pilot and positive control.** Before the run, `D_PILOT=load-g1`, with
the offsets at 0 as in the run (Clock state), starts each arm once with the
run's argv, warms it up and sends, in this order: b1 at
1,024, 16,384, 65,536 and 130,048, c1 and b2 at 130,048, then b1 at 16,384
again. It keeps, per request, `prompt_n`, `usage.prompt_tokens`,
`timings.prompt_ms`, the finish reason, generated and reasoning lengths, draft
and acceptance counts, the batch starts and checkpoints the log shows, and
whether the request was answered within the registered limit and within 900 s;
per server, the buffer lines of both contexts, `n_ubatch`, `n_ctx_seq`, the
K/V types and the peak memory from the runner's own memory sampler, the only
sampler that runs in the pilot. Prompt processing is the one time it keeps:
the cost and the limits are updated from it, since the prompt times they were
planned on were measured with the offsets. It keeps nothing from which a
decode rate could be derived: `predicted_ms`, the request's wall time and the
log's timing lines are removed and file times flattened, as in Phase D, and
the host's samplers do not run. A crash is resumed as in the run, but within
the pilot's one invocation a request gets up to four attempts and no arm-run
ends at its fifth crash. P and O crashes do not fail the pilot, except that
load failures stop it as below: a request whose four attempts all ended in
crashes of those classes, and that did not stop the pilot, is reported, with
each crash's class and error in the pilot's addendum, and the checks below
that need an answer use the other requests; every arm needs at least one
answered request at each level, or the pilot fails. The pilot judges no arm;
an arm's own crashes are judged in the run. Pilot requests have a 900 s limit,
so that a prompt time above the registered limit is measured, not ended as a
hang. A pilot request unanswered within 900 s while its server is alive is a
hang: the pilot stops and is run once more once the kernel log and the card's
state have been read; if that one hangs too, Phase G does not run under this
text. `bench/g_control.py` then checks:

- every request is answered within four attempts and within 900 s, except one
  whose four attempts all ended in P or O crashes without stopping the pilot
  as a load failure;
- `prompt_n` and `usage.prompt_tokens` equal the manifest in every request,
  the second 16,384-token request included (no reuse);
- both contexts show `n_ubatch = 512` and `n_ctx_seq` equal to `-c`, and the
  target `K (f16)`;
- no `Drafts may degrade` line;
- each request's logged batch starts are 0, 24, every 2,048 after 24 below
  n - 516, n - 516 and n - 4: the batches the prompts were built for;
- every arm's peak is at least 512 MiB under the 24,123 MiB CUDA reports;
- the pilot ran at stock clocks: its record shows both offsets read back as 0
  after they were set, every check of the card as the zeroed one, and the
  offsets restored at the end, with no `OFFSETS_NOT_RESTORED`.

The checks of `n_ubatch`, `n_ctx_seq` and `K (f16)` apply to each server that
answered a request; every server's log, answered or not, is checked for an
allocation failure and for `Drafts may degrade`.

The second and fifth checks are detectors that a pilot cannot show firing; the
harness tests run each on a log fixture that should fire (a reused prefix, a
batch start off the computed ones) and one that should not. The memory margin
is 512 MiB because the runner's note on `-c`
(`bench/retest_runner.py:290-296`) records 120 MiB allocations failing at a
peak of 23,946 MiB, 177 MiB under this card's CUDA total, and the runner's
sampler, every 0.5 s, misses transients. The estimate for depth 2 at `-c
131072`, from peaks measured at the default `-ub` this phase uses, leaves 524
to 534 MiB, close to the margin, so the margin may fail. A server whose log
shows an allocation failure (`out of memory`, `failed to allocate`), while
loading or serving, is a failed margin like a peak above 23,611 MiB. A server
that is not ready within 300 s, or exits before it is ready, without such a
line is a crash, resumed as above; with no Xid 109 against it, that crash is a
load failure. If all four attempts of a request end in crashes, at least one
of them a load failure, the pilot stops, and after the kernel log and the
card's state have been read it is run again, once, at the same context; if the
rerun stops the same way, Phase G does not run under this text. If the margin
fails, every arm moves to `-c 122880` with a top level of 121,856 (744 to 754
MiB estimated), then to `-c 114688` with 113,664 (964 to 974), each by a dated
addendum and a new pilot. If both fail, Phase G does not run under this text.
If the batch starts differ from the reading above, the counts are reported and
the run waits for a revision. Any other failure is a harness fault: it is
repaired and the pilot run again. The pilot also counts how many responses
reach 512 tokens, as Phase A's did. Its prompt times are written to `pp.json`,
and `analysis/g_predictions.py --pp` turns them into the run's cost and the
limits, both written in the dated addendum that records the pilot, before
the run. The run therefore runs on a later commit than its pilot: the
control accepts the pilot when its commit is an ancestor of the run's and
only PREREGISTRATION.md differs between the two.

**Analysis.** Rate: `predicted_n / predicted_ms` per request, prompt processing
excluded, as in Phase A. For arm a, document p, block b and level L,
d(a, p, b, L) is the log rate less the baseline's for p, b and L, and
e(a, p, b, L) = d(a, p, b, L) - d(a, p, b, 1024). Each quantity is averaged
over the blocks in which it is defined, then over documents, with Phase A's
document and block terms and Welch-Satterthwaite degrees of freedom; results
are shown as ratios. Four families, Bonferroni within each:

- **The question:** e for depths 1 and 2 at 65,536 and at the top level,
  98.75 % intervals. The gain shrinks when the interval lies below 1, grows
  when above, and is not shown to change otherwise.
- **The decision:** d for depths 1 and 2 at 65,536 and at the top level,
  98.75 %.
- **The choice:** depth 1 against depth 2 at both levels, one-sided 97.5 %
  upper bounds against 0.98 (shown more than 2 % slower when below), Phase
  A's rule.
- **The step:** for depths 1 and 2, the log of the step cost at the top level
  less at 1,024, one-sided 97.5 % lower bounds; the step cost rises when its
  bound is above 0. A request's step cost S_N is its step time,
  `predicted_ms` over steps (n - 1 - accepted, accepted from the server's
  statistics line differenced per request, as `analysis/e_more.py` reads
  it), over the plain-token time of the baseline's request for the same
  document, block and level, `predicted_ms / (predicted_n - 1)`. It needs no
  acceptance, so it isolates cost.

**Placebo and the run's positive control.** The baseline's six blocks, in run
order, form three pairs; for each document, level and pair, the log rate of
the first block less the second's is a placebo d, and the placebo e follows as
above. The two blocks of a pair run the same server with the same argv; they
differ in time and in the baseline's position in the Williams rows. The
placebo e at 65,536 and at the top level, at 98.75 %, must both contain 1. If
either excludes 1, the estimator's error terms do not hold for this run and no
verdicts are computed. The placebo d is described, not a gate: a shift between
blocks cancels in every registered contrast, since each is taken within a
block. A document enters the placebo at a level if at least two of its three
pairs are defined there; with fewer than six documents the placebo is not
computed and that level gets no verdicts. This is stricter than a comparison's
own threshold, on purpose: a document with four complete blocks may have as
few as one complete pair, so the placebo can withhold the verdicts at a level
that a comparison could judge. Depths 1 and 2 at 1,024 against no speculation
(98.75 %, prediction 2) are the known positive: Phase A's gain on short
prompts. If neither is shown faster, the run says so and no decision is taken.
The estimator is tested before the run on synthetic data with a planted
interaction and with none, and the placebo on synthetic data with a drift
between blocks that differs by level (which it must catch), with a uniform one
(which cancels) and with none.

**Sensitivity analyses,** each reported beside the four families; no decision
rests on them, and the report says which verdict any of them reverses. A
verdict at a level that an analysis leaves not judged is reported as not
reached there, not as reversed. The placebo is computed once, on the main
reading, and each analysis keeps its result: a level whose placebo was not
computed gets no verdicts in any analysis, and a placebo that excludes 1
leaves none. Each analysis recomputes only the comparisons' own thresholds
(four blocks a document, six documents a level) on the requests it keeps;
cells left out in the main reading stay out:

- without the (document, level) cells in which any response, in any arm and
  block, holds some 200-character span three or more times (a repetition
  loop, which a drafter predicts well);
- without every term that uses a request sent within 60 s of its server
  becoming ready, for every server instance except instance 1 of an arm-run in
  the square (a retry invocation's instance 1 is not excepted): a restarted
  card starts cooler, and the survey of Phases A to E, with the offsets,
  found crashes more frequent at a higher boost clock. Instance 1 of each
  arm-run in the square is left in: every arm-run starts it on the same
  documents, b1 then c1, so its start cancels within a block, and a window of
  300 s from it would leave b1, c1 and b2 out of every arm-run at Phase B's
  pp512 rates (`analysis/g_predictions_output.md`) and no level judged.
  Dropping every request after a restart would leave little if crashes came
  as often as they did with the offsets, and how often they come at stock
  clocks with these prompts is not known;
- without every term that uses a request answered in a retry round;
- over only the cells in which every request reached 512 tokens.

**Described, not judged:** everything at 16,384; the 1,024 ratios; depth 2
against depth 1 by level and its change from 1,024; the trend from 16,384 to
the top level, within the sparse kernels; acceptance by position and tokens a
step by level; prompt processing time by arm and level, with MTP against
without, and request wall time per generated token; the baseline's retention
by level against Phase B's random-token figures, measured with the offsets;
the maximum clocks recorded when the offsets were zeroed; SM clock, power and
the power-cap bit inside each decode window and the 10 s before each request
(`analysis/a_more.py`'s method), since a top-level fill runs for tens of
seconds right before its decode; text identity, length ratios and
200-character repeats against the baseline; whether each response names the
answer written in `bench/g_sources.json` (the written answer found in the
response, case and final punctuation aside, so a paraphrase reads as not
named); the tokens before and after `</think>` in each response; a copy
measure, the share of generated tokens that lie in a run of eight or more
tokens found verbatim in the prompt, by arm and level and against acceptance;
every result per genre; crashes by arm, level and class; rate against requests
since a restart; every Xid line. Token counts come from `bench/g_prompts.py`'s
tokenizer, which loads no weights and needs no GPU, since responses carry no
token ids without `logprobs`.

The time split, read against the three models. With drafting per step from
the server's timer differenced per request and the rest of the step as step
less drafting, rho_draft(L) is the growth of drafting per step from 1,024 to L
over the growth of a plain token's time, and rho_rest the same for the rest
(`analysis/g_more.py`):

| model | rho_draft, depth 1 / 2 | rho_rest, depth 1 / 2 | sum, depth 1 / 2 |
|---|---|---|---|
| M1 shared | 0.1 / 0.2 | 1.1 / 1.1 | 1.2 / 1.3 |
| M2 per query | 0.1 / 0.2 | 2.2 / 3.3 | 2.3 / 3.5 |
| M3 per pass | 1.0 / 2.0 | 2.0 / 2.0 | 3.0 / 4.0 |

rho_draft separates host work from device work and rho_rest shared from per
query; mixtures fall between. The drafting timer can also hold the end of the
head's re-run, which the server submits without waiting (Phase F), so part of
rho_rest can appear in rho_draft; their sum is free of that. Described with the
nearest row, not scored.

**Decision.** For later phases with one request at a time whose requests reach
65,536 tokens or more:

- if depth 1's ratio to no speculation has a 98.75 % lower bound above 1.01 at
  both 65,536 and the top level, MTP at depth 1 stays for them, unless depth 1
  is shown more than 2 % slower than depth 2 at both levels and depth 2's lower
  bounds are above 1.01 at both, when depth 2 is used for them;
- otherwise, if depth 2's lower bounds are above 1.01 at both levels, depth 2;
- otherwise no speculation for them, and the README says MTP was not shown
  faster on prompts of that length on this host.

Requests below 65,536 tokens keep Phase A's depth 1. A level not judged, or
an arm failing, gives no decision there; if none can be taken, depth 1 stays,
labelled untested above 65,536 tokens. A comparison the rule needs that is
not judged (its level not judged, its placebo not computed, or an arm in it
failing) is read as unknown: a decision is taken when every outcome the
unknown comparisons could have gives the same setting, and otherwise none is
taken. A depth's condition fails as soon as one of its two levels is judged
and does not pass. A positive-control comparison that is not judged is not
shown faster. If depth 1 fails the crash rule, it is not kept by default:
requests of 65,536 tokens or more run without speculation until a registered
rerun, and the README says why. The README states, beside the
decision, the P crashes per attempt of the chosen setting and of no
speculation at 65,536 and above, and that the decision was measured with the
card at stock clocks.

**Predictions.** From `analysis/g_predictions.py` (output
`analysis/g_predictions_output.md`): Phase A's tokens a step (1.80, 2.16) and
step costs (1.380, 1.600), held fixed; Phase B's f16 tg128 retention at the
middle of each level's decode, at the level's mean realised count, giving x' =
0.0631, 0.1451 and 0.2437 at 16,384, 65,536 and 130,048; and the three cost
models. A derivation, not evidence: acceptance is assumed not to change with
length, Phase B's retention was measured on random token ids, and both phases
ran with the clock offsets; the ratios taken from them are assumed to hold at
stock clocks (Clock state). The source points to M2 and M3; M1 is the
alternative the run must be able to show.

1. Without speculation, decode at the top level runs at 0.75 to 0.85 of its
   rate at 1,024 (point estimate; the script gives 0.804).
2. At 1,024, depths 1 and 2 are faster than no speculation (98.75 % lower
   bound above 1).
3. The gain shrinks: at the top level the interactions of depths 1 and 2 are
   shown below 1. M2 and M3 put them at 0.884 and 0.813 for depth 1 and 0.811
   and 0.773 for depth 2; M1 at 1.026 and 1.038. At 65,536 the point estimates
   are below 1 (M2 and M3: 0.922 and 0.870 for depth 1, 0.869 and 0.840 for
   depth 2).
4. The step cost rises: S_1 and S_2 at the top level over their values at
   1,024 are shown above 1. M2 and M3 put them at 1.131 to 1.230 and 1.233 to
   1.294; M1 at 0.974 and 0.963.
5. Depth 2's margin over depth 1 at the top level is below its margin at
   1,024 (point estimate of the ratio of the two). M2 and M3 give 0.917 and
   0.951, M1 1.012.

Prediction 3 is scored on the top level; the point estimates at 65,536 are
reported beside its score and not scored. A prediction about both depths is
not scored when either MTP arm fails the crash rule, or when a comparison it
uses is not judged. Predictions 1 and 5 are point estimates, scored when at
least six documents are kept, and not scored in a run without verdicts.

Prediction 4 is derived without acceptance; a rise in acceptance with length
could hide what prediction 3 expects. Under M3 the decision is close: depth
1's ratio at 130,048 is 1.059, against a 98.75 % half-width near 6.3 % for
eight documents from the document term alone (from Phase A's interval), so
its lower bound would sit near 1. With the fallback's top level of 121,856 or
113,664 the interactions move by at most 0.016.

**Not in this phase.** Requests in flight; thinking off; q8_0 target K/V with
MTP; `p_min` truncation; depths above 2; prompt reuse between requests; CUDA
graphs off; a 32K level; a second baseline; any `-ub` other than the default;
the card with its clock offsets applied, and which of the two offsets is tied
to the hang (`docs/xid_findings.md`); contexts above 131,072.

**Cost.** A planning figure, updated before the run. At Phase B's pp512 rates
and Phase A's decode rate, both measured with the offsets, arm-runs of 11.2 to
11.5 min and six blocks 3.41 h; at twice those prompt times, 5.75 h; both
before crashes. A crash, resumed, costs about 0.6 min at 1,024 and 1.6 min at
the top level; no number of crashes is planned, since no rate for these
prompts at stock clocks is known. The load pilot takes about 10.5 min at Phase
B's rates and Phase A's decode rate, each fallback pilot as much again. The
run's cost is then recomputed from the pilot's prompt times by
`analysis/g_predictions.py --pp` and stated in the pilot's addendum; that
figure, not these, is the run's cost line. The prompt build and the token
counts after the run load no weights.

**Revision of 2026-12-08, before any Phase G data.** No Phase G run, smoke
test or pilot had taken place, and no Phase G prompt had been sent to a
server. After the replay session of 2026-12-08 on the clock offsets
(`docs/xid_findings.md`, "The clock offsets, 2026-12-08"), the owner decided
that Phase G and later phases run with both offsets at 0 for the whole run,
the load pilot included, restored to +100 and +800 afterwards with the host's
boot configuration unchanged, and at the default `-ub`. This revision drops
`-ub 128` from every arm and from the checks that rested on it, which now
expect `n_ubatch = 512` and batch starts at n - 516 in place of 128 and n -
132; adds the clock state and what it does to the comparison with earlier
phases; drops the crashes expected in the run and the share of top-level first
attempts expected to crash, which came from the crash rates seen with the
offsets; restates the limits' margins and the cost, which used the `-ub 128`
prefill factor; marks Phase B's fault rate in the crash rule's figures as
measured with the offsets; changes the resume rule's crash gate to the zeroed
check; and adds the clock state to the pilot's checks. The questions, the
arms' names and their other flags, the prompts and manifest, levels,
estimators, families, predictions, decision rule, crash classes and the hang
and crash rules are unchanged, and so is the resume rule except that its crash
gate is the zeroed check. The text before this revision is at cd91984.

**Readings written in before any Phase G data, 2026-12-08.** Writing the
harness showed places where this text was silent. These were filled from
the readings the harness takes, after a review against the text and before
any Phase G run: what a missing request is for the retry rounds and where
the per-request stop is checked (Resume); that the 32-token and ending rule
leaves a cell out without deciding whether a request counts; that the pilot
may sit on an earlier commit than the run, with only this file changed
between them; which servers the pilot's configuration checks apply to; how
the sensitivity analyses use the placebo and the left-out cells; how
comparisons that are not judged enter the decision, and what follows if
depth 1 fails the crash rule; how the predictions are scored; how the answer
check matches; and that the cleanup pauses the runner's server with the runner
(Clock state). The limit formula's wording (Hang) now matches
`analysis/g_predictions.py`. Nothing else changed.

### Addendum of 2026-12-08: the memory margin failed, so `-c 122880`

The load pilot ran on 2026-12-08 on commit ed951a8, at `-c 131072` with both
clock offsets at 0 (`results/pilot/gload_20261208_074549`). Each arm
answered its seven requests on its first server and at the first attempt,
and no server crashed. `bench/g_control.py` failed the pilot on the memory
margin alone. The peaks from the runner's sampler were 22,613 MiB for
`baseline`, 23,901 MiB for `spec-mtpe-n1` and 23,903 MiB for
`spec-mtpe-n2`, against at most 23,611 MiB, 512 under the 24,123 MiB CUDA
reports: both MTP arms failed the margin, and the baseline did not.

Therefore, as registered (Load pilot and positive control), every arm moves
to `-c 122880` with a top level of 121,856, and a new load pilot follows at
that context before the run. The arms, the other levels and every rule above
apply as written, with 121,856 as the top level.

The fallback's prompts were built by `bench/g_prompts.py` with 121,856 in
place of 130,048 (`--ctx 122880`). Their manifest is a file of its own,
`bench/g_prompts_manifest_122880.json`, and their prompt files go to
`bench/g_build/prompts_122880/`; the registered manifest and its files are
unchanged. The 24 prompts at 1,024, 16,384 and 65,536 are the registered
manifest's, entry for entry, with the same file sha256. At 121,856 the
counts with thinking on are 121,640 to 121,855. The build kept every partial
piece out of 160 to 230 tokens as before, but two prompts at 121,856 have a
partial piece in the range of 150 to 340 tokens named under "The Xid 109
hang": b1 has one of 290 tokens and b4 one of 268. The registered prompts
have none there.

The context and the sha256 of its manifest, the line `bench/run_d.sh` and
`analysis/g_report.py` read before a run at this context:

`-c 122880` `1c1f322d7b2fcd2f77399e2d270e6ec396bbf45889cddcb3f05d32eacf14d04d`

The code that adds the length to `bench/g_prompts.py` (its levels for each
`-c`, from `FALLBACK_TOPS` beside `LENGTHS`; `LENGTHS` itself keeps the four
registered levels, so the registered manifest is unchanged) and lets
`analysis/g_predictions.py` take the top level from the manifest (`--ctx`),
together with the runner, the driver's prompt check, `bench/g_control.py` and
the reports, is commit c57e387418acfb158b96f1fcc79cbcc537e7ce93, which also
adds the manifest. The planning figures at this top level, from
`analysis/g_predictions.py --ctx 122880`, are in
`analysis/g_predictions_output_122880.md`.

### Addendum of 2026-12-08: the margin failed at `-c 122880`, so `-c 114688`

The load pilot at `-c 122880` ran on 2026-12-08 on commit ae345d2, with both
clock offsets at 0 (`results/pilot/gload_20261208_094721`). An earlier start
on the same commit was refused by the driver's preflight before anything on
the card changed: the unit-test process ended with a segmentation fault in
the Python interpreter, and the pilot was started again. A start before that,
on commit e510322, was refused at the same preflight by a test that failed
because `analysis/g_predictions.py` read untracked results; that was
repaired (pull request #33) before ae345d2.

Each arm answered its seven requests on its first server and at the first
attempt, and no server crashed. `bench/g_control.py` failed the pilot on the
memory margin alone. The peaks from the runner's sampler were 22,397 MiB for
`baseline`, 23,649 MiB for `spec-mtpe-n1` and 23,651 MiB for
`spec-mtpe-n2`, against at most 23,611 MiB: both MTP arms failed the margin
again, and the baseline did not.

Therefore, as registered, every arm moves to `-c 114688` with a top level of
113,664, and a new load pilot follows at that context before the run. The
arms, the other levels and every rule above apply as written, with 113,664
as the top level. This is the last fallback the registration provides: if
the margin fails at `-c 114688` as well, Phase G does not run under this
text.

The prompts were built by `bench/g_prompts.py` with 113,664 in place of
130,048 (`--ctx 114688`) with commit c57e387 (pull request #32), and their
manifest is `bench/g_prompts_manifest_114688.json`; the 24 prompts at 1,024,
16,384 and 65,536 are the registered manifest's, entry for entry. At 113,664
the counts with thinking on are 112,916 to 113,659: b4 holds 748 tokens under
the level, and has a partial piece of 248 tokens, in the range of 150 to 340
named under "The Xid 109 hang"; the other seven prompts at 113,664 have none
there, and none has a partial piece in 160 to 230. The planning figures at
this top level, from `analysis/g_predictions.py --ctx 114688`, are in
`analysis/g_predictions_output_114688.md`.

The context and the sha256 of its manifest, the line `bench/run_d.sh` and
`analysis/g_report.py` read before a run at this context:

`-c 114688` `b1981537e38a28e5c5e7bad220ca62019a6a6f49ee77b31db901f4026c2f0e34`

### Addendum of 2026-12-08: the pilot at `-c 114688`, its limits and its cost

The load pilot at `-c 114688` ran on 2026-12-08 on commit c095a3e, with both
clock offsets at 0 (`results/pilot/gload_20261208_101610`; maximum clocks
2,130 and 9,751 MHz once zeroed, and the offsets restored to +100 and +800
afterwards). Each arm answered its seven requests on its first server and at
the first attempt, within the registered limits, and no server crashed. The
peaks from the runner's sampler were 22,183 MiB for `baseline`, 23,401 MiB
for `spec-mtpe-n1` and 23,403 MiB for `spec-mtpe-n2`, under the 23,611 MiB
allowed. `bench/g_control.py` passed the pilot, with no failed check.

The pilot's prompt times (`pp.json`), through
`analysis/g_predictions.py --ctx 114688 --pp`, put the longest prompt time
at each level at 0.4, 4.5, 18.9 and 35.1 s, and the slowest request at 5.3,
9.6, 24.8 and 42.2 s. Neither exceeds a third of its limit at any level.
The limits of the rule under "Hang" therefore apply as registered, with
113,664 as the top level, and no other limits are written here.

The same output puts an arm-run at 10.8 min for `baseline` and 11.1 min for
each MTP arm, a block at 33.0 min and the six blocks at 3.30 h, before crashes
and retry rounds. This is the run's cost line. The run follows on a commit
whose tree differs from c095a3e's only in this file.

### Phase G results, 2026-12-08

Run `results/g1_20261208_110258`, on main at 5bab643, at `-c 114688` with a
top level of 113,664, after the load pilot
`results/pilot/gload_20261208_101610` on c095a3e; the tree of 5bab643 differs
from c095a3e's only in this file, and the driver's control accepted the pilot
(`g_control_check.txt`). The two earlier pilots,
`results/pilot/gload_20261208_074549` at `-c 131072` and
`results/pilot/gload_20261208_094721` at `-c 122880`, failed the memory margin
(addenda above). The driver started at 11:02, the square ran from 11:10:51 to
14:00:21 (10,170 s, or 2.8 h, against the 3.30 h of the pilot's cost line),
and the driver wrote `RUN_COMPLETE` at 14:00:21. Reports:
`analysis/g_report_g1_20261208_110258.md` (`analysis/g_report.py`) and
`analysis/g_more_g1_20261208_110258.md` (`analysis/g_more.py`). Regenerating
them needs more than a checkout: `analysis/g_report.py` checks the pilot's
commit with git, so it needs a full clone, and `analysis/g_more.py` counts
tokens with gguf-py and the model file, which is not in the repository. The
run gives verdicts.

The card ran at stock clocks throughout. The driver read the offsets as 100
and 800, set both to 0, read back 0 and 0, recorded maximum clocks of 2,130
and 9,751 MHz and passed `bench/gpu_state.sh --expect-zeroed 2130,9751`; at
the end it restored +100 and +800, read them back and passed `--expect`
(`offsets.txt`). Every request row records the offsets as zeroed.

**Requests and crashes.** 576 of 576 requests counted: three arms, six
blocks, 32 requests each. Every request was answered at its first attempt on
the first server of its arm-run, within its limit, with `prompt_n` and
`usage.prompt_tokens` equal to the manifest's count and no `Drafts may
degrade` line, so both retry rounds had nothing to send. No (document, level)
cell was left out by the 32-token or ending rule. No server crashed and
nothing hung: no P, D or O crash in any arm, and `kernel.log` holds no Xid
line ("-- No entries --"). The crash rule finds neither MTP arm failing (0 own
crashes against the baseline's 0, p 1.0000). b4's prompt at 113,664, the one
prompt here with a partial piece in the 150 to 340 tokens named under "The
Xid 109 hang" (248 tokens), was answered in all 18 of its requests. In all
576 requests the logged batch starts were the ones computed from the source.

**Placebo.** The placebo e contained 1 at both levels: 0.9974 (98.75 %: 0.9935
to 1.0012) at 65,536 and 1.0000 (0.9896 to 1.0106) at 113,664, each over 8
documents with two or more pairs. The placebo d, described, was 1.0007,
1.0014, 0.9981 and 1.0007 at the four levels.

**The four families and the positive control** (ratios; 98.75 % intervals for
the question, the decision and the positive control; 95 % intervals, whose
upper or lower end is the registered one-sided 97.5 % bound, for the choice
and the step; 8 documents and 6 blocks in every row):

| family | arm | level | ratio | interval | verdict |
|---|---|---|---|---|---|
| question (e) | `spec-mtpe-n1` | 65,536 | 0.9959 | 0.9511 to 1.0428 | not shown to change |
| question (e) | `spec-mtpe-n1` | 113,664 | 0.9902 | 0.9398 to 1.0434 | not shown to change |
| question (e) | `spec-mtpe-n2` | 65,536 | 0.9850 | 0.9527 to 1.0183 | not shown to change |
| question (e) | `spec-mtpe-n2` | 113,664 | 0.9677 | 0.9273 to 1.0099 | not shown to change |
| decision (d) | `spec-mtpe-n1` | 65,536 | 1.3181 | 1.2886 to 1.3484 | above 1.01 |
| decision (d) | `spec-mtpe-n1` | 113,664 | 1.3107 | 1.2687 to 1.3540 | above 1.01 |
| decision (d) | `spec-mtpe-n2` | 65,536 | 1.3884 | 1.3350 to 1.4440 | above 1.01 |
| decision (d) | `spec-mtpe-n2` | 113,664 | 1.3641 | 1.3060 to 1.4248 | above 1.01 |
| choice | depth 1 against depth 2 | 65,536 | 0.9494 | 0.9289 to 0.9703 | depth 1 more than 2 % slower |
| choice | depth 1 against depth 2 | 113,664 | 0.9608 | 0.9383 to 0.9838 | not shown more than 2 % slower |
| step (S) | `spec-mtpe-n1` | 113,664 against 1,024 | 1.0064 | 0.9946 to 1.0183 | not shown to rise |
| step (S) | `spec-mtpe-n2` | 113,664 against 1,024 | 1.0086 | 0.9945 to 1.0229 | not shown to rise |
| positive control (d) | `spec-mtpe-n1` | 1,024 | 1.3236 | 1.2771 to 1.3718 | faster |
| positive control (d) | `spec-mtpe-n2` | 1,024 | 1.4096 | 1.3376 to 1.4855 | faster |

MTP's gain was not shown to change with the length of the prompt: every
interaction's interval contains 1, though all four point estimates are below
it. The step cost was not shown to rise from 1,024 to 113,664. The positive
control passed: both depths were faster than no speculation at 1,024.

**Decision.** Depth 1's lower bounds, 1.2886 at 65,536 and 1.2687 at 113,664,
are above 1.01. Depth 1 was shown more than 2 % slower than depth 2 at 65,536
but not at 113,664, so the exception for depth 2, which needs both levels,
does not apply. As the rule gives it: for later phases with one request at a
time whose requests reach 65,536 tokens or more, MTP at depth 1 stays; below
65,536, Phase A's depth 1. P crashes per attempt at 65,536 and above: 0 of 96
for `spec-mtpe-n1` and 0 of 96 for `baseline` (and 0 of 96 for
`spec-mtpe-n2`). The decision was measured with the card at stock clocks, at a
top level of 113,664 tokens.

**Predictions.**

| prediction | result |
|---|---|
| 1. without speculation, the top level at 0.75 to 0.85 of 1,024's rate | holds: 0.8446 |
| 2. depths 1 and 2 faster than no speculation at 1,024 | holds |
| 3. the gain shrinks: e at the top level shown below 1 for depths 1 and 2 | fails: 0.9902 and 0.9677, neither shown below 1 |
| 4. the step cost rises: S at the top level over at 1,024 shown above 1 | fails: 1.0064 and 1.0086, neither shown above 1 |
| 5. depth 2's margin over depth 1 smaller at the top level (point estimate below 1) | holds: 0.9773 |

Beside prediction 3, not scored: at 65,536 the point estimates were below 1,
0.9959 and 0.9850, as it said. Against the three cost models at 113,664
(`analysis/g_predictions_output_114688.md`): M1 put e at 1.024 and 1.035, M2
at 0.894 and 0.825, M3 at 0.827 and 0.789; S(113,664) / S(1,024) at 0.977 and
0.967 (M1), 1.119 and 1.212 (M2), 1.209 and 1.267 (M3); and depth 2's margin
at 1.011 (M1), 0.923 (M2) and 0.954 (M3). The report puts every measured e and
S nearest M1, although the reading of the source had pointed to M2 and M3; the
measured e at 113,664 were below 1 and the measured S above it, where M1 put
each on the other side.

**Sensitivity analyses.** Without repetition loops, without requests sent
within 60 s of a restart, and without requests answered in a retry round, each
analysis kept all 576 requests and left no cell out, and every verdict was the
same: there were no loops, no restarts and no retry rounds. Over only the
cells in which every request reached 512 tokens, 16 cells were left out, and
every comparison, the four families and the positive control, was "not
reached": no book response reached 512 tokens, so all 16 book cells went, and
the four code documents left at each level are fewer than the six a level
needs. No verdict was reversed.

**Described, not judged** (`analysis/g_report_g1_20261208_110258.md`,
`analysis/g_more_g1_20261208_110258.md`):

- **Retention without speculation.** Against 1,024, the baseline kept 0.9588
  of its decode rate at 16,384, 0.8919 at 65,536 and 0.8446 at 113,664. Phase
  B's f16 tg128 retention against its empty-cache rate, on random token ids
  and with the offsets, interpolated linearly to the middle of each level's
  decode (`analysis/g_predictions.py`), gives 0.941, 0.873 and 0.822; Phase B
  measured no length between 65,536 and 131,072.
- **The gain by level.** d for depth 1 was 1.3236, 1.3248, 1.3181 and 1.3107
  from 1,024 to 113,664, and for depth 2 1.4096, 1.4033, 1.3884 and 1.3641;
  e at 16,384 was 1.0009 and 0.9956. The trend from 16,384 to 113,664 was
  0.9893 at depth 1 and 0.9720 at depth 2.
- **Depth 2 against depth 1.** 1.0650 at 1,024, 1.0593 at 16,384, 1.0533 at
  65,536 and 1.0408 at 113,664; its change from 1,024 at 113,664, 0.9773.
- **Books and code** (means over their requests). Depth 1's e at 65,536 and
  113,664 was 1.0191 and 1.0195 for the books and 0.9733 and 0.9618 for the
  code; depth 2's 0.9785 and 0.9497 for the books and 0.9915 and 0.9861 for
  the code.
- **Acceptance and tokens a step.** Depth 1's acceptance went from 0.847 at
  1,024 to 0.826 at 113,664 and its tokens a step from 1.848 to 1.825; depth
  2's from 0.639 to 0.625 and from 2.277 to 2.248. In the books, depth 1's
  acceptance rose from 0.826 to 0.854 and depth 2's fell from 0.672 to 0.618;
  in the code, depth 1's fell from 0.856 to 0.811 and depth 2's was 0.625
  and 0.629.
- **Where the step's time went.** A plain token took 8.199 ms at 1,024 and
  9.688 ms at 113,664; a depth-1 step 11.437 and 13.598 ms, 1.009 and 1.258 of
  it drafting; a depth-2 step 13.493 and 16.077 ms, 1.881 and 2.374 drafting.
  Against the growth of a plain token's time, rho_draft was 0.12 to 0.17 at
  depth 1 and 0.24 to 0.33 at depth 2, and the sum of rho_draft and rho_rest
  1.41 to 1.51 and 1.58 to 1.74. M1 gives sums of 1.2 and 1.3, M2 2.3 and
  3.5, M3 3.0 and 4.0; the report puts every level nearest M1. The rho_draft
  values are near M1's and M2's 0.1 and 0.2, far from M3's 1.0 and 2.0.
- **Prompt processing and wall time.** MTP's prompt took 1.135 to 1.139 times
  no speculation's at 1,024 and 1.091 to 1.098 times at 16,384 and above; at
  113,664 the prompt took 31,472 ms without speculation, 34,567 ms at depth 1
  and 34,535 ms at depth 2. Counting the prompt, a request's wall time over
  its generated tokens, averaged over requests, at 1,024 was 9.75 ms without
  speculation, 7.95 at depth 1 and 7.52 at depth 2; at 65,536 it was 77.97,
  82.97 and 81.22, and at 113,664 105.87, 110.45 and 113.06. At 65,536 and
  113,664, counting the prompt, both depths took longer per generated token
  than no speculation. The book responses, short and of different lengths in
  each arm, weigh most in that average, which therefore does not order the two
  depths; in the code responses, all 512 tokens long, it was 44.33, 45.47 and
  45.10 ms at 65,536 and 72.39, 76.31 and 75.89 at 113,664.
- **Clocks and power.** In the decode windows the mean SM clock was 1,911 to
  1,916 MHz and the mean power 352 to 379 W by arm and level. The power-cap
  bit was set in 21 to 36 of each arm and level's 106 to 179 samples.
- **Responses.** 288 of the 576 responses reached 512 tokens: every code
  response and no book response; the book responses stopped at 45 to 385
  tokens. With depth 1 at 1,024, 6 of 48 responses were identical to the
  baseline's; at every other arm and level, none. Length ratios against the
  baseline were 0.974 to 1.046, and no response held a 200-character span
  three times. 12 of the 24 book responses in every arm and level named the
  written answer, and none of the code responses did.
- **Thinking and copying.** Without speculation, responses had on average 179
  to 237 tokens before `</think>` by level; the code responses 284 to 406 and
  the book responses 67 to 90. The copy measure, the share of generated tokens
  in a run of eight or more found verbatim in the prompt, was 0.110 to 0.223
  in the baseline's book responses from 1,024 to 113,664 and 0.022 to 0.043 in
  its code responses. Its correlation with acceptance, over 24 responses an
  arm, level and genre, ranged from -0.894 to 0.997 with no consistent sign.

**Activity on the host.** `HOST_ACTIVITY.txt` found none of the processes it
looks for outside the driver's tree, at the start or the end. Two Claude Code
processes were running at both snapshots (`ps_start.txt`, `ps_end.txt`). One
was the session that launched the run: it edited one of its own notes twice at
about 11:03, while the driver ran its preflight, and did nothing else until
the run ended at 14:00, by that session's own record, which is not in this
repository. The other was an idle session in another directory, open since
2026-11-26, as in earlier phases; what it did is not recorded.

**Caveats.**

- Stock clocks. Every earlier phase ran with the clock offsets, so this
  phase's absolute rates and times are not comparable with those of Phases A
  to F. Its ratios can be set beside theirs only on the registration's
  assumption that ratios carry over to stock clocks (Clock state); a change
  that differs by level does not cancel in them, and its size is not known.
  The figures it borrows from them (Phase A's tokens a step and step costs,
  Phase B's retention) were measured with the offsets.
- The top level is 113,664 tokens (prompts of 112,916 to 113,659), not the
  registered 130,048: the MTP arms failed the memory margin at `-c 131072` and
  `-c 122880`. Nothing here was measured between 113,664 and 131,072 tokens.
- One card, one host, one build (`a274a3948`) and one quantisation.
- These eight documents: four novels and four concatenations of llama.cpp
  source, each with one question about its last passage. Other text, other
  questions or a question about an earlier part of the context may behave
  differently.
- One request at a time, thinking on, temperature 0, responses of at most 512
  tokens. Half the responses, the books', stopped before 512 tokens, so the
  books' rates rest on shorter responses.
- No crash at stock clocks in 576 requests, whose prompts passed many pieces of
  512 tokens, does not show that the hang cannot occur at stock clocks. Nor
  does it show that the offsets caused the earlier crashes: no arm here ran
  with the offsets, and only b4's prompt at 113,664 held a partial piece of
  150 to 340 tokens, the sizes of the replayed crashes.

## Phase H: MTP with #33778's head norm, on new prompts

Registered 2026-12-08, after Phase G's results and before any Phase H data:
no Phase H run, smoke test or pilot had taken place when this was first
committed, no Phase H prompt had been sent to a server, and nothing in this
repository records the #33778 build answering a request. The harness is
written after this text; what it must do is in `bench/H_HARNESS.md`. Every
planning figure below is printed by `analysis/h_predictions.py`, whose output
is `analysis/h_predictions_output.md`; other numbers are cited where they
appear. Any later revision is listed at the end of this section with what had
run by then.

**Questions.** llama.cpp pull request #33778, merged upstream on 2026-12-05,
after this repository's build, makes the MTP head normalise its hidden input
over the whole residual of the four streams instead of per stream (issue
#33723). (1) Does it change MTP's tokens a step and decode rate on Qwen4, at
depth 1 and at depth 2? (2) On prompts this repository has not used, which
depth should later work use under Phase A's rule (the smallest depth not shown
more than 2 % slower than the faster one), on each build? The answers decide
the build and depth of later phases.

**The two builds.** The stock build is the registered one ("Host and build").
The #33778 build is a274a3948 with the pull request's merge commit
0a069810e605f3d5486bfea489164dba46647614 cherry-picked, built on 2026-12-07
with `build_llamacpp.sh`'s configuration. Its record is
`docs/builds/a274a3948-pr33778.PROVENANCE.txt` (sha256
cb2791b91d8e790857fedbbc6a841d125e950688bf8b3e1f4c3537d41e9edf48), a copy of
the build's own (sha256
af05b58d55f282efd48111815a28ea991d8cd84f6d5ef66bad7b4e38871e0a80) with its
second line redacted: the local path of the script that wrote it and the host
name are left out. Its commit is 5ad48a0798b5a832a1b480b0031ab4efa3784f65,
whose id holds the time of the cherry-pick, and its tree, which identifies the
content, is 7e0431bce466f98658f06a81b64d7fea40fdebcf. It differs from
a274a3948 in `src/models/qwen4exp.cpp` alone, four lines added and three
removed: how `nextn.hnorm` is loaded and how the MTP graph normalises its
input. The graph without MTP is the same code in both builds. Its
`llama-server --version` prints `commit 5ad48a079` and build 12993. The stock
build was configured against OpenSSL 3.5.9's headers and this one against
3.5.10's (the record's comparison of the two builds' CMakeCache files); at run
time both load the host's one libssl. Every file of the two builds has a
different sha256, since the build directory and the build number are compiled
in; the record lists both builds' hashes, among them, for the #33778 build,
`llama-server`
b4e16285ad4708df6b296955d6276d184148bf6ed8d05e5ed013472bab4485b8 and
`libllama.so.1.1.1`, the library whose source changed,
07a779090949b3419cc340d814ef6705a7e5ebaf595e381710fdeaba3d8ccfb3. Before a run
the driver checks that the #33778 clone's tree is that tree with no file
modified, that every shared library beside each build's `llama-server` has the
sha256 the record lists, and that each binary's version names its commit; an
arm-run's server log must name its own build's commit.

**Arms.** Six: `baseline`, `spec-mtpe-n1` and `spec-mtpe-n2` on the stock
build, and the same three with the suffix `-pr33778` on the #33778 build, with
Phase E's flags. Depths 3 and 4 are left out: Phase A showed both more than
2 % slower than depth 2. One 6 x 6 Williams square, six blocks, row order
shuffled with seed 20261216. The server and requests are Phase A's, as Phase
D's "How every run works" states them: q8_0 K/V, `-c 16384`, thinking at the
template's default, temperature 0, seed 42, `max_tokens` 512, one request at
a time after a warm-up, the default `-ub`. The two builds' argv differ only in
the binary's path. Driver `bench/run_d.sh` with `D_RUN=h1`; report
`analysis/h_report.py`.

**Stock clocks.** By the owner's decision of 2026-12-08, Phase G and later
phases run with both clock offsets at 0. The load pilot and the run zero and
restore them, and check the card, as Phase G's "Clock state" says. Absolute
rates here are at stock clocks, as Phase G's are, and are not comparable with
those of Phases A to F.

**Prompts.** `bench/prompts/h_prompts.jsonl`, sha256
`dd35b1ef2d325a3a9289d19b78c52b6e508d57673f9b997abeb7af1ed8b32a04`: 100
prompts of ten kinds, ten of each, chosen by `bench/h_prompts.py` from three
pinned sources (`bench/prompts/H_PROMPTS_SOURCE.txt`): the eight kinds of
databricks-dolly-15k (brainstorming, classification, closed QA, creative
writing, general QA, information extraction, open QA, summarisation; CC BY-SA
3.0), GSM8K's test split (maths; MIT) and HumanEval (code; MIT). An item's key
is the sha256 of "20261216 <source> <id>"; an item is eligible when its user
message holds at most 4,000 characters; each kind takes the ten eligible items
with the lowest keys. The 100 are sent in key order, the same in every
arm-run, so the prompts of one kind are not sent together. The system message
is Phase A's. The user message is the dolly instruction, followed by a blank
line and its context (in dolly, mostly passages from Wikipedia) when it has
one; the GSM8K question; or "Complete the following Python function." and the
HumanEval prompt in a fenced block. `python3 bench/h_prompts.py check`
rebuilds the file from the sources and compares it byte for byte.

Spec-Bench's categories outside MT-Bench were the first candidate. Its
summarisation prompts are CNN and Daily Mail articles, whose terms of
redistribution are the publishers', and its translation prompts WMT14
sentences, whose licence Hugging Face lists as unknown. GSM8K and HumanEval
alone are two kinds, both of the sort on which Phase A's gain was largest
(maths and coding), and would weigh question (2) toward depth 2.

**Rules.** Phase G's "Rules" apply, with its per-request reading of Phase D's
"What counts" and "Stopped runs", its resume, hang and crash rules and its
crash classes P, D and O, with these changes:

- A request's server must name its own build's commit and have its own
  build's libraries. Phase G's checks of prompt tokens against a manifest,
  `n_ubatch`, `n_ctx_seq` and `K (f16)` do not apply: these prompts run at
  Phase A's argv, as in Phases A to F, and `--no-cache-prompt -cram 0` leaves
  no prefix to reuse. Phase G's other conditions on a request stand: Phase
  E's check of an MTP server's `n_max`, `n_min`, `p_min` and
  `backend_sampling`, no `Drafts may degrade` line inside the request, and a
  request whose acceptance collapsed counted and reported.
- A request unanswered within 120 s while its server lives is a hang, Phase
  G's limit at 1,024 tokens.
- The crash rule tests each MTP arm against its own build's baseline.
- A prompt is left out of every comparison if any counted request for it fails
  Phase A's 32-token or ending rule. A comparison needs, for each prompt kept,
  four blocks in which both of its requests counted (for the #33778 effect,
  all four of its requests); with more than ten of the 100 prompts left out or
  short of blocks it is not judged.

No verdict is computed from a run without `RUN_COMPLETE`, a pilot, a manifest
of the square or a retry that differs from the registered one, a prompt file
whose sha256 differs from the one above, or a #33778 build whose tree or
libraries differ from its record. A known negative that fails withholds less
(Analysis).

**Analysis.** Rate: `predicted_n / predicted_ms` per request, as in Phase A.
Tokens a step: (n - 1) / (n - 1 - accepted) per request, from the response, as
Phase E counts steps. Each comparison is Phase G's estimator with prompts in
place of documents: the log ratio of two arms' requests for a prompt in one
block, averaged over the blocks where both counted (all four requests, for the
#33778 effect) and then over prompts, with
Phase A's prompt and block terms and Welch-Satterthwaite degrees of freedom.
Families, Bonferroni within each:

- **Known negative:** `baseline-pr33778` against `baseline`, per block over
  prompts, as Phase A's noise floor: the 90 % interval must lie within 0.99 to
  1.01. It shows that the two builds decode without MTP within 1 % of each
  other and that the estimator's block term holds; it cannot see a difference
  confined to the MTP head. If it fails, or is not judged, the comparisons
  across builds (the #33778 effect and tokens a step) give no verdicts and the
  build is not switched; the comparisons within one build are still judged,
  since they compare no builds. Whether the two baselines' texts are identical
  is described; Phase A's two identical servers gave the same text in 198 of
  200 request pairs, A2's in 239 of 240.
- **Positive control and eligibility:** each MTP arm against its own build's
  baseline, 98.75 %. An arm is faster when the interval lies above 1; a depth
  is eligible on its build when its lower bound is above 1.01.
- **The #33778 effect:** at depth N, per prompt and block, the log ratio of
  `spec-mtpe-nN-pr33778` to `baseline-pr33778` less that of `spec-mtpe-nN` to
  `baseline`, decode rate, for N = 1 and 2, 97.5 %: faster, slower, or not
  shown either way. A factor that scales both arms of one build alike cancels
  in it.
- **Tokens a step:** `spec-mtpe-nN-pr33778` against `spec-mtpe-nN`, arm
  against arm, 97.5 %: higher, lower, or not shown. A baseline drafts nothing
  and its tokens a step are 1, and the count holds no time, so there is no
  offset for a baseline to cancel.
- **The choice:** depth 1 against depth 2 on each build, decode rate,
  one-sided 97.5 % upper bounds against 0.98: Phase A's rule, with Bonferroni
  over the two builds as Phase G took it over two levels.

Described, not judged: acceptance by position from the server logs and the
step cost (tokens a step over the rate ratio); the #33778 comparisons of
decode rate arm against arm, without the baselines; text identity and the
first differing character of each #33778 arm against the stock arm of its
depth; length ratios; every comparison by kind; over only the prompts whose
every request reached 512 tokens; without requests answered in a retry round;
clocks and power in decode windows; crashes by arm and class; every Xid line.

**Decision.** If no verdicts are computed, or neither stock MTP arm is shown
faster than no speculation, no decision is taken: the stock build and
Phase A's depth 1 stay, unless `spec-mtpe-n1` fails the crash rule; then later
phases run without speculation until a registered rerun, and the README says
why, as in Phase G's decision. Otherwise each build's setting is Phase A's
rule applied to it:

- if the choice shows depth 1 more than 2 % slower than depth 2: depth 2 if
  it is eligible, otherwise depth 1 if it is eligible, otherwise no
  speculation;
- otherwise: depth 1 if it is eligible, otherwise depth 2 if it is eligible,
  otherwise no speculation.

A choice not judged, or one in which an arm fails the crash rule, is read as
not shown, and a depth not judged, or whose arm fails the crash rule, is not
eligible. Later phases use the #33778 build with its setting if the known
negative holds, the #33778 effect family shows it faster at depth 1 or depth 2
and slower at neither, neither of its MTP arms fails the crash rule, and its
setting is a depth; there, a comparison not judged is neither faster nor
slower. Otherwise they use the stock build with its setting; if that is no
speculation, the README says why: MTP was not shown more than 1 % faster on
these prompts on this host, on the build chosen, or an arm failed the crash
rule.

The setting applies to one request at a time, with thinking on, on prompts
below 65,536 tokens. Requests of 65,536 tokens or more keep Phase G's depth 1,
and phases with thinking off or requests in flight keep depth 1, as Phase E
decided; they run on the build chosen here, and if that is the #33778 build,
the README says that those depths were chosen on the stock build.

**Predictions.** From `analysis/h_predictions.py`, a derivation and not
evidence. Phase A's model: a step at depth N yields tau(N) = 1 + q_0 + ... +
q_{N-1} tokens, q_k the share of steps that accepted draft position k, and
costs c(N) plain-token times; the ratio to no speculation is tau(N) / c(N).
#33778 adds no pass, so c(N) is held fixed and its effect is the change in
tau. #33723's BF16 evaluation of the MTP layer (123 rounds at depth 3) gives
q_k per stream 96.7, 60.2 and 22.8 % and with the global norm 96.7, 62.6 and
27.6 %; its C++ copy-edit workload moves q_1 from 61.4 to 70.2 %; #33778
reports acceptance at depth 3 from 46.0 to 47.5 % on mixed chat, on a GB10
with Q4_K_M. None of these was measured on this card or with UD-IQ4_XS.
Applied to Phase A's q_1 of 0.376 at depth 2, they give tau ratios of 1.0069
to 1.0249; at depth 1 q_0 is unchanged, and a relative change of 0.0084 in
q_0, one round more or fewer at position 0 in
#33723's table, would move tau by 0.37 %. The stock
arms' ratios are bounded by Phase A's eight MT-Bench categories, measured with
the offsets; the script states every assumption.

1. The known negative holds: the two baselines' 90 % interval lies within
   0.99 to 1.01.
2. Every MTP arm is faster than its own build's baseline.
3. Ratios to their own build's baseline, point estimates rounded to two
   decimals: `spec-mtpe-n1` and `spec-mtpe-n1-pr33778` 1.23 to 1.40,
   `spec-mtpe-n2` 1.21 to 1.51, `spec-mtpe-n2-pr33778` 1.22 to 1.55.
4. #33778 at depth 1: tokens a step and the #33778 effect on the decode rate
   round to 0.99 to 1.01.
5. #33778 at depth 2: tokens a step and the #33778 effect on the decode rate
   round to 1.01 to 1.02.
6. On each build depth 1 is shown more than 2 % slower than depth 2 (the
   choice's one-sided 97.5 % upper bound lies below 0.98), so that Phase A's
   rule chooses depth 2 where depth 2 is eligible; it is scored on the choice
   alone. The model puts depth 1 over depth 2 at 0.9647 on the stock build and
   0.9412 to 0.9580 on the #33778 build; at this design's precision a point
   estimate below about 0.9692 is shown.

Prediction 6 may fail: in Phase A, depth 1 over depth 2 was 1.015, 1.017 and
1.000 on MT-Bench's humanities, roleplay and writing prompts, and 80 of these
100 prompts are general instructions from dolly.

A prediction is not scored when a comparison it uses is not judged or gives
no verdict, or when it involves an arm that fails the crash rule, with one
exception: in a run without verdicts prediction 1 alone is scored, on the
known negative's interval, when the known negative was judged and the run's
prompt file and #33778 build are the registered ones.

**Size and precision.** The planning variances are the prompt, block and
residual terms of the same comparisons in Phases A, A2 and E. For the #33778
comparisons nothing earlier is alike: S1 takes the spread of depth 2 against
depth 1, two MTP arms whose drafts differ, and S2 that of `spec-mtpe-n2-p30`
against `spec-mtpe-n2` in Phase E, a change of drafts at one depth; for the
#33778 effect, a difference in differences, the two baselines' terms are added
to them. The prompt term dominates every MTP comparison and the block term
only the known negative, so prompts buy precision and a second square would
not. With 100 prompts and six blocks: the choice's one-sided bound lies 1.12 %
above its estimate, so a ratio like Phase A's 0.9647 would be shown more than
2 % slower (with Phase A's 40 prompts the bound lies 1.77 % above, and it
would not be); the #33778 effect's 97.5 % interval has a half-width of 1.30 %
(S1) or 1.08 % (S2), detecting effects of 1.79 % or 1.49 % with probability
0.80, and that of tokens a step 1.30 % or 0.64 %, detecting 1.79 % or 0.88 %.
The model's 1.0069 to 1.0249 at depth 2 may therefore go unshown in the decode
rate. The known negative's 90 % half-width is 0.20 %; the positive control's
98.75 % half-widths are 1.35 % and 2.54 %. The difference in differences adds
the baselines' variance to the arms', which takes the two contrasts as
independent; a positive correlation between them would make its half-width
smaller than planned, a negative one larger.

**Load pilot.** Before the run, `D_PILOT=load-h1`, with the offsets at 0,
starts each of the six arms once with the run's argv, warms it up and sends
the first two prompts, keeping what Phase G's load pilot keeps (its prompt
times among them, which are prefill alone) and nothing from which a decode
rate could be derived. `bench/h_control.py` then checks
that each server's log names its build's commit, that each build's libraries
have the sha256 of its record, that each MTP arm logs the registered `n_max`,
`n_min`, `p_min` and `backend_sampling` and each baseline drafts nothing, that
every arm's peak memory is at least 512 MiB under the 24,123 MiB CUDA reports,
and that the pilot ran at stock clocks, as Phase G's last check says. A failed
check is a fault of the harness or the build: it is repaired and the pilot
run again; the pilot changes nothing else. The run accepts a pilot of its own
commit, or of an ancestor whose tree differs from the run's in this file
alone, as in Phase G.

**Not in this phase.** Upstream master, which also carries #33702, #33707
and #33618 (one matrix product for the MTP block's input projection, a fusion
that removes kernel launches from every pass, and changes to the expert
kernels); depths above 2; `p_min` truncation; thinking off; requests in
flight; long prompts; the card with its clock offsets.

**Cost.** With every response taken as 512 tokens at Phase G's rates at 1,024
tokens, a block of six arm-runs takes 37.5 min and the six blocks 3.75 h,
3,600 requests, before crashes and retries; the pilot a few minutes. No crash
is planned for. The closest evidence is the replay at stock clocks, where none
of 9,147 prefills of short prompts on the `baseline` server failed
(`docs/xid_findings.md`, "The clock offsets, 2026-12-08"); Phase G's three
load pilots (63 requests) and its run (576) had none either. 17 of these 100
prompts are processed in a piece of 150 to 340 tokens, the sizes at which the
replay's prefills hung with the offsets (`analysis/h_prompts_pieces.md`, from
`python3 bench/h_prompts.py pieces`).

### Revision, 2026-12-09

Made before any Phase H data: no Phase H run, smoke test or pilot had taken
place, and no Phase H prompt had been sent to a server. The decision's first
case, when the choice shows depth 1 more than 2 % slower than depth 2, read
"depth 2 if it is eligible, otherwise no speculation". It now falls back to
depth 1 when depth 2 is not eligible and depth 1 is, so that a depth eligible
on its build is not set aside because the other one is not.
The change is commit cdd844b.

### Phase H results, 2026-12-09

Run `results/h1_20261209_021336`, on main at 4978550, after the load pilot
`results/pilot/hload_20261209_015633` on the same commit, which the driver's
control accepted (`h_control_check.txt`). An earlier attempt at the pilot,
also on 4978550, was refused at its preflight before it made a directory.
Two files had been copied into `tests/` from another repository when this one
was set up and kept out of git by `.git/info/exclude`: a test module,
`tests/test_harness_invariants.py`, and its helper
`tests/fake_llama_server.py`. The module's tests failed (110 failures, 346
errors) under `unittest discover`, which the preflight has run since Phase
H's harness. Both files were moved out of `tests/` and the pilot was run
again unchanged
(`results/chain_h_20261209/README.txt`). The driver started at 02:13, the
square ran from 02:26:45 to 05:28:00 (10,875 s, or 3.0 h, against the 3.75 h
of "Cost"), and the driver wrote `RUN_COMPLETE` at 05:28:01. Report:
`analysis/h_report_h1_20261209_021336.md` (`analysis/h_report.py`, which
reproduces it byte for byte from the run's directory). The run gives verdicts.

The card ran at stock clocks throughout. The driver read the offsets as 100
and 800, set both to 0, read back 0 and 0, recorded maximum clocks of 2,130
and 9,751 MHz and passed `bench/gpu_state.sh --expect-zeroed 2130,9751`; at
the end it restored +100 and +800, read them back and passed `--expect`
(`offsets.txt`).

**Requests and crashes.** 3,600 of 3,600 requests counted: six arms, six
blocks, 100 prompts. Every request counted at its first attempt, so both retry
rounds had nothing to send, and no prompt was left out by the 32-token or
ending rule. No server crashed and nothing hung: no P, D or O crash in any
arm, and `kernel.log` holds no Xid line ("-- No entries --"). The crash rule
finds no MTP arm failing (0 own crashes against the baseline's 0, p 1.0000).
17 of the 100 prompts are processed in a piece of 150 to 340 tokens; each was
answered in all 36 of its requests.

**The families** (ratios; 100 prompts and 6 blocks in every row; 90 %
interval for the known negative, 98.75 % for the positive control, 97.5 % for
the #33778 effect and tokens a step, and 95 %, whose upper end is the
registered one-sided 97.5 % bound, for the choice):

| family | comparison | ratio | interval | verdict |
|---|---|---|---|---|
| known negative | `baseline-pr33778` against `baseline` | 0.9996 | 0.9988 to 1.0003 | within 0.99 to 1.01 |
| positive control | `spec-mtpe-n1` | 1.3073 | 1.2906 to 1.3242 | faster |
| positive control | `spec-mtpe-n2` | 1.3698 | 1.3332 to 1.4074 | faster |
| positive control | `spec-mtpe-n1-pr33778` | 1.3028 | 1.2854 to 1.3205 | faster |
| positive control | `spec-mtpe-n2-pr33778` | 1.3857 | 1.3477 to 1.4248 | faster |
| #33778 effect | depth 1 | 0.9966 | 0.9927 to 1.0005 | not shown either way |
| #33778 effect | depth 2 | 1.0116 | 1.0063 to 1.0169 | faster |
| tokens a step | `spec-mtpe-n1-pr33778` against `spec-mtpe-n1` | 0.9949 | 0.9921 to 0.9976 | lower |
| tokens a step | `spec-mtpe-n2-pr33778` against `spec-mtpe-n2` | 1.0117 | 1.0068 to 1.0167 | higher |
| choice | depth 1 against depth 2, stock build | 0.9543 | 0.9421 to 0.9667 | depth 1 more than 2 % slower |
| choice | depth 1 against depth 2, #33778 build | 0.9402 | 0.9281 to 0.9524 | depth 1 more than 2 % slower |

The known negative held: without speculation the two builds' 90 % interval,
0.9988 to 1.0003, lies within 0.99 to 1.01. At depth 2, #33778 multiplied
MTP's ratio to its own build's baseline by 1.0116 and its tokens a step by
1.0117. At depth 1 it multiplied tokens a step by 0.9949, and its effect on
the ratio was not shown either way. Every response was the same text on both
builds, in all 600 pairs of each arm (described, not judged): on these
prompts #33778 changed the tokens a step, not the text.

**Decision.** Every MTP arm's lower bound is above 1.01, so all four are
eligible. On each build the choice shows depth 1 more than 2 % slower than
depth 2, so Phase A's rule gives depth 2 on both. The known negative holds,
the #33778 effect family shows the #33778 build faster at depth 2 and slower
at neither depth, and neither of its MTP arms fails the crash rule, so later
phases use the #33778 build at depth 2, for one request at a time, with
thinking on, on prompts below 65,536 tokens. Requests of 65,536 tokens or
more keep Phase G's depth 1, and phases with thinking off or requests in
flight keep depth 1, as Phase E decided; those depths were chosen on the
stock build and run on the #33778 build. The decision was measured with the
card at stock clocks.

**Predictions.**

| prediction | result |
|---|---|
| 1. known negative within 0.99 to 1.01 | hit: 0.9996, 0.9988 to 1.0003 |
| 2. every MTP arm faster than its own baseline | hit |
| 3. ratios in the registered ranges | hit: 1.31, 1.37, 1.30 and 1.39 |
| 4. #33778 at depth 1, tokens a step and effect 0.99 to 1.01 | hit: 0.99 and 1.00 |
| 5. #33778 at depth 2, tokens a step and effect 1.01 to 1.02 | hit: 1.01 and 1.01 |
| 6. depth 1 more than 2 % slower than depth 2 on each build | hit |

Prediction 6 had been marked as one that may fail, since depth 1 was not
slower than depth 2 on Phase A's humanities, roleplay and writing prompts.
By kind of prompt, depth 1 over depth 2 on the stock build was above 1 on
brainstorming (1.0148), creative writing (1.0140) and general questions
(1.0054), and below it on the other seven kinds, from 0.9897 on open
questions to 0.8872 on code; five of those seven are dolly's, among them
closed questions at 0.9056. These by-kind figures are geometric means of
per-request ratios, described and not judged.

**Described, not judged.** Acceptance at the first draft position was 0.824
on `spec-mtpe-n1` and 0.815 on `spec-mtpe-n1-pr33778`; at depth 2 it was 0.816
and 0.804 at the first position and 0.434 and 0.473 at the second. Arm
against arm without the baselines, #33778's decode rate was 0.9961 (0.9927 to
0.9996) at depth 1 and 1.0112 (1.0060 to 1.0163) at depth 2. 49 of the 100
prompts had at least one response shorter than 512 tokens; over the other 51,
depth 1 over depth 2 was 0.9803 on the stock build and 0.9650 on the #33778
build, and `spec-mtpe-n1` over `baseline` 1.2756; with more than ten prompts
left out, none of these is judged. In decode windows the card ran at a mean
SM clock of 1,917 to 1,920 MHz in every arm, at 353 W without speculation and
358 to 370 W with it.

### Phase H, described after the results, 2026-12-09

Written after the results from `analysis/h_more_h1_20261209_021336.md`
(`analysis/h_more.py`, which prints this text). Nothing in it is judged; the
verdicts and the decision in the results stand.

Each arm gave each prompt a response of the same length in all 6 blocks, so a
prompt's 6 request pairs fall in one class, and the classes below are sets of
prompts. Of each arm's 600 responses, 318 to 336 were cut at the 512-token
cap, 126 to 150 of them before any answer text; how much further a response
with thinking on would have run was not measured. Every arm reached the cap at
all 10 general questions, at 9 of the 10 brainstorming and 9 of the 10
creative-writing prompts and at 8 of the 10 code prompts; no arm reached it at
any of the 10 maths prompts or at 8 of the 10 closed questions.

Median decode rate in tokens a second, over the responses shorter than 128
tokens (3 to 5 prompts, not the same ones in every row) and over those at the
cap:

| arm | shorter than 128 tokens | at the cap |
|---|---|---|
| `baseline` | 123.6 | 123.1 |
| `spec-mtpe-n1` | 169.6 | 156.0 |
| `spec-mtpe-n2` | 195.6 | 157.3 |
| `baseline-pr33778` | 123.2 | 123.0 |
| `spec-mtpe-n1-pr33778` | 172.7 | 154.3 |
| `spec-mtpe-n2-pr33778` | 199.1 | 157.9 |

Ratios over the request pairs in which both responses reached the cap and in
which both stopped before it, geometric means of per-request ratios, with the
prompts behind them:

| comparison | both at the cap | prompts | both before it | prompts |
|---|---|---|---|---|
| `spec-mtpe-n1` over `baseline` | 1.2756 | 51 | 1.3471 | 43 |
| `spec-mtpe-n2` over `baseline` | 1.3001 | 53 | 1.4596 | 44 |
| `spec-mtpe-n1-pr33778` over `baseline-pr33778` | 1.2698 | 51 | 1.3466 | 43 |
| `spec-mtpe-n2-pr33778` over `baseline-pr33778` | 1.3146 | 53 | 1.4778 | 44 |
| `spec-mtpe-n1` over `spec-mtpe-n2` | 0.9796 | 53 | 0.9195 | 42 |
| `spec-mtpe-n1-pr33778` over `spec-mtpe-n2-pr33778` | 0.9643 | 53 | 0.9083 | 42 |

MTP's gain was smaller at the prompts whose responses ran to the cap than at
those that stopped before it, and so was depth 2's margin over depth 1. At the
cap, depth 1 over depth 2 was 0.9796 on the stock build and 0.9643 on the
#33778 build; before it, 0.9195 and 0.9083. These are point estimates over 53
and 42 prompts, and the rule judges a bound, not an estimate. Of the summed
log ratio of depth 1 over depth 2 over all 600 pairs, the pairs that stopped
before the cap hold 75 % on the stock build and 66 % on the #33778 build. The
two classes are different prompts, so these figures do not separate the part
of a response being decoded from the kind of prompt. The classes are also
chosen by response length, which speculation changes; for that reason, among
others, Phase A's revision rejected such a set as its primary analysis. Phase
H's registration describes, and does not judge, one set chosen by length, the
prompts at which every request reached the cap (51 here), and gives no reason
for it. For `spec-mtpe-n1` over `baseline` and `spec-mtpe-n1-pr33778` over
`baseline-pr33778`, the class at the cap is that set; the other classes here,
taken comparison by comparison, were not registered. The results section's
0.9803 and 0.9650 are over those 51 prompts; the table keeps, for each
comparison, the prompts at which its own two arms did.

The run is one session. Its 6 blocks, each with its own server starts, gave
`spec-mtpe-n1` over `baseline` from 1.3032 to 1.3113 and depth 1 over depth 2
on the #33778 build from 0.9364 to 0.9439; no second session on another day,
as A2 was for Phase A, has been run, and the intervals in the results cover
this session alone.

### Erratum to the #33778 build record's note, 2026-12-15

Phase H's registration above says that the repository copy of the #33778 build
record has its second line redacted, the local path of the script that wrote
it and the host name left out. The unredacted file, with the sha256 the copy
cites, was committed in `b436b8d`, which is in this repository's history, and
the host name stands in other committed files, among them the kernel log lines
the reports quote. The copy leaves the line out of the file; it does not keep
it out of the repository.

## Phase I: MTP depth on responses of up to 2,048 tokens, read in windows

Registered 2026-12-09, after Phase H's results and before any Phase I data: no
Phase I run, smoke test or pilot had taken place when this was first
committed, and no client in this repository asks for a streamed response
(`bench/retest_runner.py` and `bench/prefill_replay.py` send `stream` false),
so nothing here records one. The harness is written after this text; what it
must do is listed under "What the harness must do" and is set out in full in
`bench/I_HARNESS.md` before any of it is written. Every planning figure below
is printed by `analysis/i_predictions.py`, whose output is
`analysis/i_predictions_output.md`; other numbers are cited where they appear.
Any later revision is listed at the end of this section with what had run by
then.

**Why.** Phase H chose depth 2 on the #33778 build. On that build, its
description after the results found that the request pairs whose responses
stopped before the 512-token cap hold 66 % of the summed log ratio of depth 1
over depth 2, and over the 51 prompts at which every request of the build's
three arms reached the cap, depth 1 over depth 2 was 0.9650, against 0.9402
over all 100. How the rates run past 512 tokens was not measured, though 126
to 150 of each arm's 600 responses were cut there with thinking still under
way and no answer text, and Phase H is one session.

**Questions.** On the #33778 build, one request at a time, thinking on:
(1) which depth Phase A's rule chooses when responses run to 2,048 tokens,
over whole responses, on Phase H's 100 prompts and on the 51 of them whose
responses ran to its cap; (2) whether MTP's gain over no speculation falls
from the first 512 tokens of a response to tokens 513 to 1,024 and 1,025 to
2,048, within the responses that run that far; (3) whether this run's first
512 tokens reproduce Phase H's ratios. The answer to (1) sets the depth of
later phases; (2) and (3) are reported with it and change nothing.

**Build.** The #33778 build alone, as Phase H registered it: its record is
`docs/builds/a274a3948-pr33778.PROVENANCE.txt` (sha256
cb2791b91d8e790857fedbbc6a841d125e950688bf8b3e1f4c3537d41e9edf48), its
commit 5ad48a0798b5a832a1b480b0031ab4efa3784f65 and its tree
7e0431bce466f98658f06a81b64d7fea40fdebcf. The driver checks the clone's tree
and status, the libraries' sha256 and the binary's version line as it did
for Phase H, and every arm-run's server log must name commit 5ad48a079. Later
phases use this build (Phase H's decision); the stock build is not run.

**Arms.** Four, in one 4 x 4 Williams square, four blocks, row order shuffled
with seed 20261217: `baseline-pr33778`, `spec-mtpe-n1-pr33778` and
`spec-mtpe-n2-pr33778`, whose requests are streamed, and
`spec-mtpe-n2-pr33778-nostream`, the depth-2 server again with requests not
streamed (the known negative, below). The server is Phase A's, with Phase E's
flags, as Phase H ran it on this build: q8_0 K/V, `-c 16384`, one slot, the
default `-ub`. The two depth-2 arms have the same argv. Driver
`bench/run_d.sh` with `D_RUN=i1`; report `analysis/i_report.py`.

**Stock clocks.** As in Phases G and H: both clock offsets at 0 for the load
pilot and the run, set, read back, checked and restored as Phase G's "Clock
state" says.

**Prompts.** `bench/prompts/h_prompts.jsonl`, sha256
`dd35b1ef2d325a3a9289d19b78c52b6e508d57673f9b997abeb7af1ed8b32a04`: Phase H's
100 prompts, sent in the file's order with Phase H's system message, so that
question 3 compares the same prompts. The long set is the 51 prompts at which
`baseline-pr33778`, `spec-mtpe-n1-pr33778` and `spec-mtpe-n2-pr33778` reached
the 512-token cap in every block of Phase H (`results/h1_20261209_021336`);
`analysis/i_predictions_output.md` lists them. Phase A's revision rejected a
set chosen by response length as its primary analysis, since speculation
changes the length. This set is chosen by Phase H's lengths, before this run,
so this run's lengths do not choose it; it still rests on lengths that Phase
H's MTP arms produced.

**Requests.** Phase H's: temperature 0, seed 42, thinking at the template's
default, no `logprobs`, `cache_prompt` false, one request at a time after a
warm-up, with `max_tokens` 2048: a response ends when the model stops or at
2,048 tokens. The longest prompt in Phase H was 774 tokens, so a request
needs at most 2,822 of the 16,384 tokens of context, and `-c 16384` stands.
The three streamed arms add `"stream": true`, `"stream_options":
{"include_usage": true}` and `"timings_per_token": true`; the non-streamed
arm sends the same body with `"stream": false` and without `stream_options`.

**What a streamed response carries.** Read in the #33778 clone at 5ad48a079.
The server makes one partial result for each generated token whose text it can
send (`send_partial_response`, `tools/server/server-context.cpp` 2344-2385; a
token whose text ends inside a multibyte character makes none). The chat
parser turns the result into chunks, one for each change to the parsed
message, and with `timings_per_token` only the last of them carries `timings`
(`tools/server/server-task.cpp` 1122-1175): the cumulative `predicted_n` and
`predicted_ms`, and on an MTP arm `draft_n` and `draft_n_accepted` once the
server has drafted: they are written only when the drafted count is above 0
(`tools/server/server-common.cpp` 164-167), the first token takes the path
without a draft (server-context.cpp 4861), and drafts are counted as they are
made (3919), so an MTP arm's chunks before its first non-empty draft, like a
baseline's, carry neither. Both are read as 0 where they are absent. A token
can therefore make several chunks: the first token's result opens with a chunk
that names the role; a token that ends the reasoning and starts the answer
makes one chunk for each; and a token whose text the parser holds back (part
of a tag, for instance) makes none, its counts arriving with a later token's
`timings`. The end of a stream is different (server-task.cpp 454-518, the
events written by `format_oai_sse`, `tools/server/server-common.cpp`
1926-1943, and `data: [DONE]` from server-context.cpp 5504): chunks with the
text the parser still held, without `timings`; a chunk with `finish_reason`,
without usage or `timings`; a last chunk with empty `choices` that carries the
usage and the final `timings`; then `data: [DONE]`. No chunk carries
`finish_reason`, the usage and `timings` together. A comment line (`:`) is
sent if no result comes for 30 s (`--sse-ping-interval`, `common/common.h`
657). The final `timings` are the ones a non-streamed response carries, so a
streamed request's whole-response rate is the quantity Phase H read. In an MTP
step the time is taken once (server-context.cpp 4988) and `predicted_n` rises
by one for each token of the step (5023), so the chunks of one step carry the
same `predicted_ms`.

**Windows.** Window 1 is tokens 1 to 512 of a response, window 2 tokens 513
to 1,024, window 3 tokens 1,025 to 2,048. Only chunks that carry `timings`
place a window. A window's end is the last such chunk with the same
`predicted_ms` as the first one whose `predicted_n` reaches 512 (1,024): the
end of the step that generated the window's last token, as far as the stream
shows it. Window 3 ends at the final `timings`. Window 1's rate is
`predicted_n / predicted_ms` at its end, Phase H's rate for a response cut
there; a later window's rate is the rise in `predicted_n` over the rise in
`predicted_ms` since the previous window's end. A response has a window when
it reaches the window's last token, except that window 1 of a response
shorter than 512 tokens is the whole response, as in Phase H. Tokens without
a chunk of their own are counted only from the rise in `predicted_n` between
consecutive chunks that carry `timings`. Held-back tokens move a window's end
in two ways. When the last tokens of a step carry no `timings` of their own,
the end falls up to two tokens (the depth) short of the step's end, and those
tokens fall in the next window without their time. When every token of the
step that generated token 512 (1,024) is held back, or a hold runs past the
end of that step, the first chunk to reach it belongs to a later step: the
window ends late, at that step's end, and holds more tokens with their time.
The report counts, for each arm and window, the ends placed more than the
depth past the window's last token, and the tokens without a chunk of their
own. Window 1 is not exactly what Phase H measured: near its cap the server
shortened the last drafts so that token 512 ended a step (`get_n_draft_max`,
server-context.cpp 609-627), while here the step that generates token 512 may
generate one or two more.

**Streaming and the known negative.** With `stream` on, the server parses
the whole message again for each partial result (`common_chat_session::feed`,
`common/chat.cpp` 2072-2080, called for each result from
`tools/server/server-queue.cpp` 586), so its work for each token grows with
the response. That runs in the server's process, on the vCPUs 0 to 7 its
decoding threads use. Whether it costs decode time is not known. If it does,
the cost grows with the tokens sent a second, which are most at depth 2, and
with the position in the response, which is what question 2 compares. The
known negative is therefore the depth-2 server with and without streaming:
`spec-mtpe-n2-pr33778` against `spec-mtpe-n2-pr33778-nostream`, whole
responses, per block over prompts, as Phase A's noise floor, its 90 %
interval within 0.99 to 1.01. It shows that streaming and the reader cost the
arm that sends the most tokens a second less than 1 % of its whole-response
rate, and that the estimator's block term holds; it cannot see a cost
confined to late windows that averages out over a response. A non-streamed
baseline was the alternative: the baseline sends the fewest tokens a second,
so it would be the arm least likely to show a cost. Two streamed baselines
would test the block term and not streaming. If the known negative fails or
is not judged, the run gives no other verdict: every other comparison sets
streamed arms against each other or against Phase H, and a cost that rises
with the tokens sent a second would differ between the depths, while later
phases do not stream.

**Rules.** Phase H's "Rules" apply, with its resume, retry rounds, crash
classes P, D and O and crash rule, each MTP arm (`spec-mtpe-n1-pr33778`,
`spec-mtpe-n2-pr33778` and `spec-mtpe-n2-pr33778-nostream`) tested against
`baseline-pr33778`, with these changes:

- A request unanswered within 120 s while its server lives is a hang, as in
  Phase H. A streamed request is answered when `data: [DONE]` arrives. At the
  slowest rate Phase H recorded, 2,048 tokens take 16.9 s. A stream that ends
  with an error event, or whose connection closes without `data: [DONE]`, is
  not answered: if its server died, it is a crash, classed as Phase H classes
  crashes; if its server lives, the attempt does not count and its request is
  sent again in the retry rounds, as a request that does not count is in Phase
  H.
- A streamed request counts only if it was read to its end: a chunk with
  `finish_reason`, then the chunk with the usage and the final `timings`, then
  `data: [DONE]`, with no error event; every chunk that carries `timings` has
  `predicted_n` and `predicted_ms`; on an MTP arm, once such a chunk carries
  `draft_n` and `draft_n_accepted`, every later one does too, and before it
  both are read as 0; no counter, so read, falls from one such chunk to the
  next; a chunk without `timings` is only the role chunk, a chunk followed by
  one that carries the same token's `timings`, or one of the closing chunks;
  and the final `predicted_n` equals the usage's `completion_tokens`.
  Otherwise it counts as in Phase H.
- A prompt is left out of every comparison if any counted request for it
  fails Phase A's 32-token or ending rule. A comparison needs, for each prompt
  kept, three of the four blocks in which both of its requests counted. Over
  the 100 prompts it is not judged with more than ten of them left out or
  short of blocks, over the long set with more than five of its 51, and a
  window comparison is not judged with fewer than 20 prompts.

No verdict is computed from a run without `RUN_COMPLETE`, a pilot, a
manifest of the square or a retry that differs from the registered one, a
prompt file whose sha256 differs from the one above, or a build whose tree or
libraries differ from its record; and none but the known negative's when the
known negative fails or is not judged (above).

**Analysis.** Rate: `predicted_n / predicted_ms` from a request's final
`timings` (the whole response), and by window as above. Tokens a step in a
window: the rise in `predicted_n` over the rise in `predicted_n` less that in
`draft_n_accepted`, read as 0 where it is absent (in window 1, Phase H's (n -
1) / (n - 1 - accepted)). Each comparison is Phase H's estimator: the log
ratio of two arms' requests for a prompt in one block, averaged over the
blocks where both counted and then over prompts, with Phase A's prompt and
block terms and Welch-Satterthwaite degrees of freedom. Families, Bonferroni
within each:

- **Known negative:** as above, 90 %.
- **Positive control and eligibility:** `spec-mtpe-n1-pr33778` and
  `spec-mtpe-n2-pr33778` against `baseline-pr33778`, whole responses, the 100
  prompts, 97.5 %. An arm is faster when the interval lies above 1; a depth is
  eligible when its lower bound is above 1.01.
- **Question 1, the choice:** depth 1 against depth 2, whole responses, over
  the 100 prompts and over the long set, each with Phase A's one-sided 95 %
  upper bound (the upper end of the two-sided 90 % interval, as
  `analysis/a_report.py` computes it with two depths) against 0.98. Depth 1 is
  shown more than 2 % slower only when both bounds lie below 0.98. A rule that
  needs both is an intersection-union test and needs no correction for the
  two; Phase H's one-sided 97.5 % was a Bonferroni correction over its two
  builds, and this run has one. Over the 100 prompts each prompt weighs the
  same, and the prompts whose responses stop early, where depth 2's margin is
  widest, would carry the choice again; the long set asks the question of the
  responses that run on.
- **Question 2, the windows:** at depth N (1 and 2) and window w (2 and 3),
  per prompt and block, the log ratio of `spec-mtpe-nN-pr33778` to
  `baseline-pr33778` in window w less the same in window 1, over the request
  pairs in which both responses reached window w's last token (1,024 or
  2,048), 98.75 %: MTP's gain falls (the interval lies below 1), rises (above
  1), or neither is shown. The prompts are those whose responses reach the
  window in this run, not the long set; they are chosen by this run's
  lengths, which speculation changes, and the question is asked of the
  responses that run that far. Both windows come from the same two responses,
  so the position in a response is separated from the kind of prompt, though
  not from what the model writes at that position.
- **Question 3, window 1 against Phase H:** over the 100 prompts, window 1,
  `spec-mtpe-n2-pr33778` over `baseline-pr33778` and `spec-mtpe-n1-pr33778`
  over `spec-mtpe-n2-pr33778`. (a) Phase H's verdicts at Phase H's levels:
  depth 2 faster than no speculation (its 98.75 % interval above 1), depth 2
  eligible (that interval's lower bound above 1.01), and depth 1 shown more
  than 2 % slower than depth 2 (one-sided 97.5 % upper bound below 0.98); each
  recurs or does not. (b) The difference of this run's window 1 from Phase H:
  per prompt, the mean of the log ratio over this run's blocks less its mean
  over Phase H's six (`results/h1_20261209_021336`), averaged over prompts,
  with a prompt term and each run's block term and Welch-Satterthwaite degrees
  of freedom, 97.5 %: window 1 differs from Phase H (the interval excludes 1)
  or no difference is shown. A difference has three possible sources, which
  this design does not separate: the session (another day, other server
  starts), streaming, which Phase H did not use, and Phase H's shorter drafts
  near its cap.

Described, not judged: the known negative over the long set and over the
requests that reached 2,048 tokens; whether the two depth-2 arms' texts are
identical; each arm's rate and tokens a step by window; the ratios weighted by
tokens (each arm's tokens over its decode time, summed over prompts); the
responses that reached 1,024 and 2,048 tokens, and those cut with no answer
text; every comparison by kind; the window ends placed late and the tokens
without a chunk of their own; the client's receive times; clocks and power in
decode windows; crashes by arm and class; every Xid line.

**Decision.** No decision is taken, and Phase H's setting, the #33778 build at
depth 2, stays, if no verdicts are computed, if the known negative fails or is
not judged, or if neither `spec-mtpe-n1-pr33778` nor `spec-mtpe-n2-pr33778` is
shown faster than no speculation over whole responses (the positive control),
as in Phase H's decision. Then, if `spec-mtpe-n2-pr33778` or
`spec-mtpe-n2-pr33778-nostream` fails the crash rule, later phases run without
speculation until a registered rerun. The README says which case it was.
Otherwise Phase A's rule, over whole responses:

- if question 1 shows depth 1 more than 2 % slower than depth 2 on both sets:
  depth 2 if it is eligible, otherwise depth 1 if it is eligible, otherwise no
  speculation;
- otherwise: depth 1 if it is eligible, otherwise depth 2 if it is eligible,
  otherwise no speculation.

A comparison with an arm that fails the crash rule is not judged, extending
Phase H's reading (which read only a choice or a depth so), so a failure of
either depth-2 arm leaves the known negative not judged, and no decision is
taken. Question 1 not judged on one set or both, because too many prompts were
lost or because `spec-mtpe-n1-pr33778` fails the crash rule, is read as not
shown, as Phase H read a choice not judged, and the second branch applies:
Phase A's rule keeps the smaller depth unless the larger one is shown faster,
and a comparison that could not be judged has shown nothing. A depth not
judged, or whose arm fails the crash rule, is not eligible, so with
`spec-mtpe-n1-pr33778` failing the second branch gives depth 2 if it is
eligible and otherwise no speculation.

The README says why the setting is what it is. Depth 1: depth 1 was not shown
more than 2 % slower than depth 2 on both sets with responses of up to 2,048
tokens, so Phase A's rule gives depth 1; or question 1 could not be judged on
a set, for the reason given, and was read as not shown. Depth 2: depth 1 was
shown more than 2 % slower on both sets; or depth 1 was not eligible, with the
reason. Depth 1 also when depth 1 was shown more than 2 % slower on both sets
but depth 2 was not eligible and depth 1 was, with the reason. No speculation:
MTP was not shown more than 1 % faster on these prompts, with responses of up
to 2,048 tokens, on this host; or an arm failed the crash rule, named.

The setting applies to one request at a time, with thinking on, on prompts
below 65,536 tokens, on the #33778 build. Responses past 2,048 tokens were not
measured. Requests of 65,536 tokens or more keep Phase G's depth 1, and phases
with thinking off or requests in flight keep depth 1, as Phase E decided and
Phase H kept. Questions 2 and 3 change nothing; the README reports them
beside the decision.

**Predictions.** From `analysis/i_predictions.py`, a derivation and not
evidence. Phase H's requests are carried past 512 tokens under three
scenarios, block by block: a response Phase H cut at the cap runs to 2,048
tokens, and one that stopped before it is the same response; past 512 tokens
(a) each arm keeps its own rate on that prompt, (b) depth 2 decodes at depth
1's rate, its margin gone, or (c) both MTP arms decode at the baseline's rate,
MTP's gain gone. Every token past 512 also takes longer as the K/V cache
grows: Phase B's q8_0 decode at 16,384 tokens of context ran at 0.8730 of the
rate at 0, and a token's time is taken as linear in the context. For the
windows, a plain token's cost grows with the cache, and a step's grows with it
either once (the cache read once for the step) or once for each verified
position; the model sees only the cache, not a change in what the model writes
later in a response. How likely an outcome is under a scenario takes each
estimate as normal about the scenario's ratio with the planning standard
error, the two sets' estimates correlated 0.68, an approximation from the long
set's share of the 100 prompts and the two errors.

1. The known negative holds: the 90 % interval lies within 0.99 to 1.01.
2. Both MTP arms are faster than the baseline over whole responses, and both
   are eligible.
3. Over whole responses, point estimates rounded to two decimals: depth 1
   over the baseline 1.18 to 1.30, depth 2 over the baseline 1.23 to 1.39,
   depth 1 over depth 2 0.94 to 0.96 over the 100 prompts and 0.97 to 0.99
   over the long set.
4. Over the 100 prompts the choice shows depth 1 more than 2 % slower than
   depth 2; over the long set it does not, so the two-set rule gives depth 1.
   The model gives depth 2 with probability 0.529 in scenario a, 0.001 in b
   and 0.001 in c.
5. MTP's gain in windows 2 and 3 over window 1 rounds to 0.99 to 1.00 at each
   depth, and no change is shown either way.
6. On window 1, `spec-mtpe-n2-pr33778` over `baseline-pr33778` rounds to 1.39
   and `spec-mtpe-n1-pr33778` over `spec-mtpe-n2-pr33778` to 0.94, as in Phase
   H; all three of question 3(a)'s verdicts recur (depth 2 faster, depth 2
   eligible, depth 1 more than 2 % slower), and for neither ratio is window 1
   shown to differ from Phase H. In Phase A and A2, the same design on two
   days, these two ratios moved by 0.007 % and 0.054 %.

Prediction 4 is close to even in scenario a: there the long set's ratio,
0.9650, lies just under the 0.9656 below which it is shown at four blocks,
and the long set is shown with probability 0.80 only when its true ratio is
0.9585 or below. Over the 100 prompts every scenario is shown with a
probability of at least 0.969, so the rule's outcome turns on the long set.
Prediction 5 may fail on what the model leaves out: Phase H's gain was lower
on the prompts whose responses ran to the cap, and how much of that is the
kind of prompt and how much the text written late in a long response is what
question 2 asks.

A prediction is not scored when a comparison it uses is not judged or gives
no verdict, or when it involves an arm that fails the crash rule, with one
exception: in a run without verdicts prediction 1 alone is scored, on the
known negative's interval, when the known negative was judged and the run's
prompt file and build are the registered ones.

**Size and precision.** Phase H's terms by prompt and block, for the same
comparisons on this build, stand for this run's. The prompt term dominates
every MTP comparison, so blocks buy little: the choice's one-sided 95 % bound
over the long set lies 1.49 % above its estimate with three blocks and 1.48 %
with six; over the 100 prompts, 1.10 % with four. With four blocks depth 1 is
shown more than 2 % slower when its estimate is below about 0.9693 over the
100 prompts and 0.9656 over the long set. A block takes about an hour, and
four blocks keep the run within 5 h when every response Phase H cut runs to
2,048 tokens and MTP gains nothing past 512 (4.39 h); five would take 4.81
to 5.48 h. With four blocks: the positive control's 97.5 % half-widths are
1.22 % and 2.53 %; the known negative's 90 % half-width is 0.28 %, with
Phase H's two depth-2 arms (same text in every pair, on the two builds) as its
stand-in; each 97.5 % half-width of question 3's difference from Phase H is
0.59 % and 0.58 % paired by prompt, with no prompt-by-run term. Nothing has
measured a window, so question 2's precision rests on stand-ins, the change in
gain taken as alike at every prompt or as varying between prompts twice as
much as the gain itself. Its 98.75 % half-width lies between 0.34 % and
4.77 % at depth 1 and between 1.00 % and 9.99 % at depth 2 with 20 prompts,
the fewest it is judged with, and between 0.28 % and 2.78 % and between
1.03 % and 5.78 % with 51. The model's change is within 1 %, so question 2
may well show nothing either way even if the model is right.

**Cost.** 1,600 requests: 3.85 h (scenario a) to 4.39 h (c) if every
response Phase H cut runs to 2,048 tokens, and 1.31 h if none runs past 512,
from Phase H's rates and its 18.1 s an arm-run and 0.116 s a request beyond
decoding; the pilot, crashes and retries add to it. No crash is planned for:
Phase H's 3,600 requests had none.

**Load pilot.** Before the run, `D_PILOT=load-i1`, with the offsets at 0,
starts each of the four arms once with the run's argv and request bodies,
warms it up and sends the first two prompts, the first of them in the long
set. A check then confirms what Phase H's control confirmed (each server's
commit, the libraries' sha256, the MTP arms' logged `n_max`, `n_min`, `p_min`
and `backend_sampling`, a baseline that drafts nothing, peak memory at least
512 MiB under the 24,123 MiB CUDA reports, and stock clocks), and that each
streamed request meets "Rules": its closing events in order, the fields of
every chunk that carries `timings`, no counter falling, only the chunks named
there without `timings`, and the final `predicted_n` equal to the usage's
`completion_tokens`; and that a window's end can be placed at every window the
response reaches. The runner checks the stream as it reads it and the pilot
keeps counts and the checks' outcomes, not the timings, so that nothing from
which a decode rate could be derived is kept. Whether the streamed and
non-streamed depth-2 responses have the same text is recorded. A failed check
is a fault of the harness or the build: it is repaired and the pilot run
again; the pilot changes nothing else. The run accepts a pilot of its own
commit, or of an ancestor whose tree differs from the run's in this file
alone.

**What the harness must do.** Written out in `bench/I_HARNESS.md`:

- run the four arms, `baseline-pr33778`, `spec-mtpe-n1-pr33778`,
  `spec-mtpe-n2-pr33778` and `spec-mtpe-n2-pr33778-nostream`, in one 4 x 4
  Williams square of four blocks shuffled with seed 20261217, the two depth-2
  arms with the same argv;
- send `max_tokens` 2048, and on the streamed arms `"stream": true`,
  `"stream_options": {"include_usage": true}` and `"timings_per_token":
  true`; the non-streamed arm's body differs only in `stream` false and no
  `stream_options`;
- read each streamed response as server-sent events, skipping comment lines,
  rebuilding the reasoning and answer text from the chunks, and keep for each
  request the end of every step (the last chunk that carries `timings` for
  each `predicted_ms`) with its `predicted_n`, `predicted_ms`, `draft_n` and
  `draft_n_accepted` (0 where absent), the number of chunks with and without
  `timings`, the tokens without a chunk of their own, the closing events'
  fields, and the client's receive time of each kept chunk; the client stays
  on vCPUs 8 to 10;
- place the window ends, count those placed late, and compute window rates
  and tokens a step, as above;
- treat a request as answered at `data: [DONE]` for the hang, and refuse one
  whose stream breaks "Rules";
- `D_RUN=i1` and `D_PILOT=load-i1` beside h1 and load-h1, reading the prompt
  file's sha256, the record's sha256 and the hang from this section as the
  driver reads them from Phase H's;
- the pilot's checks above, kept without timings;
- the report, its families, decision and predictions, with Phase H's run read
  for question 3, and each new guard with a mutation the suite kills.

**Not in this phase.** The stock build; depths above 2; thinking off;
requests in flight; long prompts; responses past 2,048 tokens; streaming's
cost on the baseline, which the known negative does not measure; the card
with its clock offsets.

### Revision, 2026-12-09, before any Phase I data

Written with the harness (`bench/I_HARNESS.md`), before any Phase I data: no
Phase I run, smoke test or pilot had taken place. Read again against the
#33778 clone at 5ad48a079, the server settles what "What a streamed response
carries" and "Rules" left open, and the harness follows it:

- A client cannot see that a chunk without `timings` is "followed by one that
  carries the same token's timings": no chunk names its token, and `created`
  counts whole seconds. One result makes at most one chunk for the reasoning
  and one for the answer, in that order, with `timings` on the last
  (`common/chat.cpp` 244-261, `tools/server/server-task.cpp` 1156-1168). The
  rule read is that structure: within the stream, a chunk without `timings` is
  a reasoning chunk immediately followed by an answer chunk that carries them.
- The closing chunks before the `finish_reason` chunk are at most one with
  reasoning text and then one with answer text, the final result's changes. A
  response cut inside its reasoning may close on a lone reasoning chunk.
- The role chunk carries the `timings` when the first token's text changes
  nothing in the parsed message. A token that leaves the generated text ending
  inside a multibyte character makes no result at all, so a stream whose first
  tokens do so has no role chunk, and its first `timings` carry a
  `predicted_n` above 1 (2 when the second token completes the character);
  each token before it counts as one without a chunk of its own.
- A status other than 200, the server's reply when its first result is an
  error (`tools/server/server-context.cpp` 5439-5442), is not answered, as an
  error event is not.
- After a stream breaks, the runner waits 5 s for its server to exit. A server
  that has exited makes the attempt a crash; one still running makes it an
  attempt that does not count. Before it sends each request the runner counts
  the `new prompt` lines in the server's log, which tells each request's own
  part of the log apart. When the next request's connection is refused or
  closed before any status line, and the log holds a part of the broken
  request's own and none of the next request's, the server is taken to be
  going down with the broken stream: the runner stops it, the crash is the
  broken request's, classed from that request's part, and the next request is
  sent again as one not yet tried. The report names both requests and weighs
  that sending's prompt once in the crash rule. A request that does not count
  and gives no prompt tokens of its own weighs, as Phase H weighs a crash of
  unknown count, its prompt's count from the arm's answered requests, else
  from other arms'. In every other case the next request keeps its own crash;
  one with no status line by its deadline is a hang, as any request is.
- Prediction 4 is scored on question 1's two verdicts: depth 1 shown more than
  2 % slower than depth 2 over the 100 prompts and not over the long set. The
  depth the rule then gives also rests on eligibility, which prediction 2
  scores.
- A stream that breaks during a server's warm-up fails the warm-up, and is
  counted as Phase H counts a warm-up that fails.

### Revision, 2026-12-12, before any Phase I data: new file, depths 3 and 4

Written after Phase M's results and before any Phase I data. The only Phase I
data so far is the load pilot `results/pilot/iload_20261210_001039`, which ran
the four arms registered above on the old file and whose control passed; no
Phase I run or smoke test has taken place. Phase M decided that later phases
use the new file at depth 2, and its "What the outcome changes next" said that
Phase I's registration would be revised to run on the new file, before any
Phase I data and in a commit of its own; this is that revision. The text above
stays as it was written, as the record of what was registered. Every planning
figure below is printed by `analysis/i2_predictions.py`, whose output is
`analysis/i2_predictions_output.md`, and `python3 analysis/i2_predictions.py
--section` prints this subsection whole.

**What stands.** This revision replaces Phase I's registration above and its
revision of 2026-12-09, except the following, which stand as written: "Build";
"Stock clocks"; "Prompts"; "What a streamed response carries"; the first two
items of "Rules", the hang and when a streamed request counts; the first
paragraph of "Analysis", up to its families; "Described, not judged"; and the
items of the revision of 2026-12-09 but the one on prediction 4. No standing
part names an arm of this run: the arms "Prompts" names are Phase H's, whose
run defines the long set. Every other part of the text above is replaced, and
what of it still holds is restated below.

**Why the depths change.** Phase M chose depth 2 on the new file by Phase A's
rule, at the 512-token cap, with depth 3 the highest estimate and depths 2, 4
and 5 near it: depth 3 over depth 2 was 1.0129 and depth 4 over depth 2
1.0042, neither shown either way, and depth 5 over depth 2 0.9721. Over the 49
prompts at which every Phase M request reached 512 tokens (described, not
judged), depth 3 over depth 2 was 0.9887. This run keeps Phase M's depth
unless responses of up to 2,048 tokens show depth 2 more than 2 % slower than
another depth on both of Phase I's prompt sets: the two-set rule of the
registration above, with depth 2 now the depth that stays. It runs depth 1,
the depth below, and depths 3 and 4, Phase M's reference and the depth above
it, and not depth 5, the slowest of depths 2 to 5 at 512 tokens.

**Questions.** On the #33778 build and the new file, one request at a time,
thinking on: (1) whether depth 2, Phase M's setting, holds when responses run
to 2,048 tokens: whether, over whole responses, it is shown more than 2 %
slower than depth 1, 3 or 4 on Phase H's 100 prompts and on the long set; (2)
whether MTP's gain over no speculation changes from the first 512 tokens of a
response to tokens 513 to 1,024 and 1,025 to 2,048, at depths 1 to 4, within
the responses that run that far; (3) whether this run's first 512 tokens
reproduce Phase M's ratios on the new file. The answer to (1) sets the depth
of later phases; (2) and (3) are reported with it and change nothing.

**The file.** Every arm loads the new file,
`models/UD-IQ4_XS-mtp1207/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf`, sha256
`9ac1d6d207656af457571f7acd06896f0af1a71c40cd14ea1c99d2c1d2bd1832`,
20,516,282,464 bytes, with its second file, as Phase M registers them ("The
two files"), on the build "Build" registers. The old file is not run. A
request's server must name the new file as the model it loads, and each MTP
server must create its draft context against it, as in Phase M.

**Arms.** Six, in one 6 x 6 Williams square, six blocks, row order shuffled
with seed 20261222, which no earlier phase or draft uses:
`baseline-pr33778-mtp1207` and `spec-mtpe-nN-pr33778-mtp1207` for N = 1, 2, 3
and 4, whose requests are streamed, and
`spec-mtpe-n2-pr33778-mtp1207-nostream`, the depth-2 server again with
requests not streamed (the known negative, below). The server is Phase A's,
with Phase E's flags, as Phases H and M ran it on this build: q8_0 K/V, `-c
16384`, one slot, the default `-ub`. Each arm's argv is that of Phase M's arm
of the same name: Phase H's argv at its depth, at depths 3 and 4 Phase H's
depth-2 argv with `--spec-draft-n-max` 3 or 4, and `-m` naming the new file;
the two depth-2 arms have the same argv. Driver `bench/run_d.sh` with
`D_RUN=i1`; report `analysis/i_report.py`. The runner's square has one block
for each arm, two for each when the number of arms is odd, and refuses a
truncated square: five arms, without depth 4, would take ten blocks (11.71 to
13.59 h), and four without the baseline would lose the positive control,
eligibility, the crash rule's reference and question 2, each of which this
registration uses.

**Requests.** Phase H's: temperature 0, seed 42, thinking at the template's
default, no `logprobs`, `cache_prompt` false, one request at a time after a
warm-up, with `max_tokens` 2048: a response ends when the model stops or at
2,048 tokens. The longest prompt in Phase H was 774 tokens, so a request needs
at most 2,822 of the 16,384 tokens of context, and `-c 16384` stands. The five
streamed arms add `"stream": true`, `"stream_options": {"include_usage":
true}` and `"timings_per_token": true`; the non-streamed arm sends the same
body with `"stream": false` and without `stream_options`. On the new file in
Phase M, the baseline and depths 1 to 3 reached the 512-token cap at all 51
prompts of the long set in every block, and depth 4 at 49.

**Windows.** This paragraph replaces "Windows" above, and the standing first
paragraph of "Analysis" reads its "by window as above" as this one. Window 1
is tokens 1 to 512 of a response, window 2 tokens 513 to 1,024, window 3
tokens 1,025 to 2,048. Only chunks that carry `timings` place a window. A
window's end is the last such chunk with the same `predicted_ms` as the first
one whose `predicted_n` reaches 512 (1,024): the end of the step that
generated the window's last token, as far as the stream shows it. Window 3
ends at the final `timings`. Window 1's rate is `predicted_n / predicted_ms`
at its end, Phase M's rate for a response cut there; a later window's rate is
the rise in `predicted_n` over the rise in `predicted_ms` since the previous
window's end. A response has a window when it reaches the window's last token,
except that window 1 of a response shorter than 512 tokens is the whole
response, as in Phases H and M. Tokens without a chunk of their own are
counted only from the rise in `predicted_n` between consecutive chunks that
carry `timings`. Held-back tokens move a window's end in two ways. When the
last tokens of a step carry no `timings` of their own, the end falls up to the
depth's tokens short of the step's end, and those tokens fall in the next
window without their time. When every token of the step that generated token
512 (1,024) is held back, or a hold runs past the end of that step, the first
chunk to reach it belongs to a later step: the window ends late, at that
step's end, and holds more tokens with their time. The report counts, for each
arm and window, the ends placed more than the depth past the window's last
token, and the tokens without a chunk of their own. Window 1 is not exactly
what Phase M measured: near its cap the server shortened the last drafts so
that token 512 ended a step (`get_n_draft_max`, server-context.cpp 609-627),
while here the step that generates token 512 may generate up to the depth's
tokens more.

**Streaming and the known negative.** With `stream` on, the server parses the
whole message again for each partial result (`common_chat_session::feed`,
`common/chat.cpp` 2072-2080), so its work for each token grows with the
response, on the vCPUs its decoding threads use. Whether it costs decode time
is not known. If it does, the cost grows with the tokens sent a second and
with the position in the response, which is what question 2 compares. On the
new file the tokens sent a second are not most at depth 2: in Phase M, at the
512-token cap, depth 3 ran at 1.4523 of the baseline's rate and depth 2 at
1.4338. The known negative is the depth-2 server, Phase M's setting, with and
without streaming: `spec-mtpe-n2-pr33778-mtp1207` against
`spec-mtpe-n2-pr33778-mtp1207-nostream`, whole responses, per block over
prompts, as Phase A's noise floor, its 90 % interval within 0.99 to 1.01. It
shows that streaming and the reader cost the depth-2 arm less than 1 % of its
whole-response rate, and that the estimator's block term holds; a cost that
rises with the tokens sent a second would be larger at depth 3, and a cost
confined to late windows that averages out over a response it cannot see. If
the known negative fails or is not judged, the run gives no other verdict:
every other comparison sets streamed arms against each other or against Phase
M, and a cost that rises with the tokens sent a second would differ between
the depths, while later phases do not stream.

**Rules.** Phase H's "Rules" apply, with its resume, retry rounds, crash
classes P, D and O and crash rule, each MTP arm,
`spec-mtpe-nN-pr33778-mtp1207` for N = 1 to 4 and
`spec-mtpe-n2-pr33778-mtp1207-nostream`, tested against
`baseline-pr33778-mtp1207`, with the two items of "Rules" above that stand and
these:

- A request's server must name its build's commit, have its build's libraries
  and name the new file as the model it loads, and an MTP server must create
  its draft context against that file.
- A prompt is left out of every comparison if any counted request for it fails
  Phase A's 32-token or ending rule. A comparison needs, for each prompt kept,
  four of the six blocks in which both of its requests counted. Over the 100
  prompts it is not judged with more than ten of them left out or short of
  blocks, over the long set with more than five of its 51, and a window
  comparison is not judged with fewer than 20 prompts.

No verdict is computed from a run without `RUN_COMPLETE`, a pilot, a manifest
of the square or a retry that differs from the registered one, a prompt file
whose sha256 differs from the one registered, a build whose tree or libraries
differ from its record, a model file whose sha256 differs from the one above,
or a server log or draft context that names another file; and none but the
known negative's when the known negative fails or is not judged.

**Families.** Bonferroni within each family over its comparisons, none across
families, as in Phases H and M:

- **Known negative:** as "Streaming and the known negative" says, 90 %.
- **Positive control and eligibility:** `spec-mtpe-nN-pr33778-mtp1207` for N =
  1 to 4 against `baseline-pr33778-mtp1207`, whole responses, the 100 prompts,
  98.75 % (Bonferroni over four depths). An arm is faster when the interval
  lies above 1; a depth is eligible when its lower bound is above 1.01.
- **Question 1, the choice:** for each alternative d of 1, 3 and 4 and each
  set, the 100 prompts and the long set, `spec-mtpe-n2-pr33778-mtp1207`
  against `spec-mtpe-nd-pr33778-mtp1207` over whole responses. On a set, depth
  2 is shown more than 2 % slower than depth d when the one-sided 98.33 %
  upper bound of that ratio (the upper end of the two-sided 96.67 % interval)
  lies below 0.98: Phase A's one-sided 95 %, Bonferroni over the three
  alternatives within a set. An alternative passes when depth 2 is shown so
  against it on both sets. Depth 2 is left only for an alternative that
  passes; if none passes, depth 2 stays. If two or more pass, the choice is
  made in Phase A's form on point estimates: each is taken at its smaller
  estimate over the two sets (depth d over depth 2), the reference is the one
  with the highest, and the choice is the smallest depth whose estimate is at
  least 0.98 of the reference's. This choice among alternatives that pass is
  not tested, and the README says so.
- **Question 2, the windows:** at depth N (1 to 4) and window w (2 and 3), per
  prompt and block, the log ratio of `spec-mtpe-nN-pr33778-mtp1207` to
  `baseline-pr33778-mtp1207` in window w less the same in window 1, over the
  request pairs in which both responses reached window w's last token (1,024
  or 2,048), 99.38 % (Bonferroni over eight): MTP's gain falls (the interval
  lies below 1), rises (above 1), or neither is shown. The prompts are those
  whose responses reach the window in this run, chosen by this run's lengths,
  which speculation changes. Both windows come from the same two responses, so
  the position in a response is separated from the kind of prompt, though not
  from what the model writes at that position.
- **Question 3, window 1 against Phase M:** over the 100 prompts, window 1,
  each `spec-mtpe-nN-pr33778-mtp1207` over `baseline-pr33778-mtp1207` for N =
  1 to 4, against Phase M's run of the same arms
  (`results/m1_20261210_164550`: not streamed, the 512-token cap, ten blocks).
  (a) Phase M's verdicts at Phase M's levels: each depth faster than no
  speculation and eligible (99 %), and against depth 3, Phase M's reference,
  depth 1 shown more than 2 % slower and depths 2 and 4 not (one-sided 98.75 %
  upper bound against 0.98); each recurs or does not. (b) The difference of
  this run's window 1 from Phase M: per prompt, the mean of the log ratio over
  this run's blocks less its mean over Phase M's ten, averaged over prompts,
  with a prompt term and each run's block term and Welch-Satterthwaite degrees
  of freedom, 98.75 % (Bonferroni over four): window 1 differs from Phase M,
  or no difference is shown. A difference has three possible sources, which
  this design does not separate: the session, streaming, which Phase M did not
  use, and Phase M's shorter drafts near its cap.

Why the rule is so. Leaving depth 2 is the union, over the three alternatives,
of an intersection over the two sets. When depth 2 is truly within 2 % of an
alternative on at least one set, that alternative passes with probability at
most 1.67 %, the level on that set, whatever the other set shows, so the
intersection needs no correction across the sets; when that holds for every
alternative, depth 2 is left wrongly with probability at most 5 %, the sum
over the three, which is why the correction is made within a set. Requiring
the same alternative on both sets is the two-set rule: one alternative shown
faster on one set and another on the other leave no depth shown faster than
depth 2 on both. Every alternative that passes has been shown more than 2 %
faster than depth 2 on both sets, so choosing among two or more changes
nothing in that error; the smaller of an alternative's two estimates takes
each at the set less favourable to it, as the rule asks both sets to agree.
Among them the choice is Phase A's: the smallest depth not more than 2 %
slower than the fastest, here on point estimates, since no test separates the
alternatives, so that a difference smaller than the rule's own margin does not
move the depth. Two other choices were considered: the higher estimate over
the 100 prompts, which would let the 100 prompts decide alone, where a prompt
whose responses stop early weighs as much as one whose responses run on, which
is what the long set was added against; and the higher of the smaller
estimates, which would take the larger depth for any difference, however
small, with nothing tested between them.

**Decision.** No decision is taken, and Phase M's setting, the new file at
depth 2, stays, if no verdicts are computed, if the known negative fails or is
not judged, or if no streamed MTP arm is shown faster than no speculation over
whole responses; then, if `spec-mtpe-n2-pr33778-mtp1207` or
`spec-mtpe-n2-pr33778-mtp1207-nostream` fails the crash rule, later phases run
without speculation until a registered rerun. Otherwise, with D the
alternative question 1 chooses, or depth 2 when none passes: D if it is
eligible, otherwise depth 2 if it is eligible, otherwise the smallest eligible
depth, otherwise no speculation. A comparison with an arm that fails the crash
rule is not judged; an alternative whose arm fails it, or that is not judged
on a set, does not pass; a depth not judged, or whose arm fails the crash
rule, is not eligible; a failure of either depth-2 arm leaves the known
negative not judged, and no decision is taken. If the setting is depth 1,
later phases run depth 1 on the old file, as Phase M decided for the depth-1
settings, since the new head was shown slower there; this run does not measure
the old file, and the README says so. The README says which case it was and
why.

The setting applies to one request at a time, with thinking on, on prompts
below 65,536 tokens, on the #33778 build and the new file, or the old file at
depth 1; responses past 2,048 tokens were not measured. Requests of 65,536
tokens or more, and phases with thinking off or requests in flight, keep what
Phase M decided for them, the old file at depth 1; this run changes nothing
there. Questions 2 and 3 change nothing; the README reports them beside the
decision.

Described, not judged, besides the paragraph above that stands: each depth's
rate and tokens a step by window, and every comparison of question 1 by window
and by kind.

**Predictions.** From `analysis/i2_predictions.py`, a derivation and not
evidence. Phase M's requests on the new file are carried past 512 tokens block
by block: a response Phase M cut at the cap runs to 2,048 tokens, and one that
stopped before it is the same response; past 512 tokens (a) each arm keeps its
own rate on that prompt, (b) every MTP arm decodes at depth 1's rate, the
deeper drafts' margin gone, or (c) every MTP arm decodes at the baseline's
rate, MTP's gain gone. Every token past 512 also takes longer as the K/V cache
grows: Phase B's q8_0 decode at 16,384 tokens of context ran at 0.8730 of the
rate at 0, and a token's time is taken as linear in the context. Phase M's
terms by prompt and block stand for this run's.

1. The known negative holds: its 90 % interval lies within 0.99 to 1.01.
2. Each of the four streamed MTP arms is faster than the baseline over whole
   responses and eligible.
3. Over whole responses, point estimates rounded to two decimals: over the
   baseline, depth 1 1.17 to 1.28, depth 2 1.25 to 1.43, depth 3 1.28 to 1.45,
   depth 4 1.29 to 1.44; depth 2 over depth 1, 3 and 4, 1.07 to 1.12, 0.98 to
   0.99, 0.97 to 1.00 over the 100 prompts and 1.02 to 1.08, 1.00 to 1.01,
   1.00 to 1.03 over the long set.
4. Depth 2 is not shown more than 2 % slower than depth 1, 3 or 4 on either
   set, so no alternative passes and the depth stays at 2 (scored on the six
   verdicts).
5. MTP's gain in windows 2 and 3 against window 1 rounds to 0.99 to 1.01 at
   each of depths 1 to 4 (scored on the point estimates). Whether a change is
   shown is not predicted: with the lower stand-in for question 2's terms,
   over the long set's 51 prompts, the end of the model's range farther from 1
   would be shown at depth 2 window 3, depth 3 window 2, depth 3 window 3,
   depth 4 window 2 and depth 4 window 3, and with the upper stand-in at none.
6. On window 1, depths 1 to 4 over the baseline round to 1.28, 1.43, 1.45,
   1.44, as in Phase M; Phase M's verdicts recur; for no depth is window 1
   shown to differ from Phase M.

Under the model, depth 2 is left with probability below 0.001 in each scenario
(at most the sum over the three alternatives of the chance that one passes on
both sets); on either set alone no alternative is shown with probability above
0.086 in any scenario. None of the scenarios lets a deeper draft gain past 512
tokens, and the low chance follows from that: in scenario a, for the model's
expected estimate to reach an alternative's threshold, that alternative's
tokens past 512 would have to run faster than its own Phase M rate by about
44.7 % over the 100 prompts and 18.3 % over the long set at depth 1; 5.5 %
over the 100 prompts and 7.4 % over the long set at depth 3; 10.4 % over the
100 prompts and 13.5 % over the long set at depth 4. Question 1 is therefore
expected to leave depth 2 where it is; what the run measures that no phase has
is question 2 and the rates of responses that run to 2,048 tokens. Where the
model's change in a window lies within question 2's half-width, question 2 may
show nothing either way even if the model is right. Prediction 6 may fail,
most likely at depths 3 and 4: here the step that generates token 512 may add
up to the depth's tokens to window 1, while Phase M's server shortened its
drafts near the cap.

What is known of the position in a response. The load pilot on the old file
sent `dolly10712_creative_writing`, in the long set, and each streamed arm's
response ran to 2,048 tokens. Its tokens a step over the whole response were
1.686 at depth 1 and 1.901 at depth 2, against 1.670 and 1.893 over the same
prompt's first 512 tokens in Phase H, the same in all six blocks; taking the
pilot's first 512 tokens as Phase H's, tokens 513 to 2,048 ran at 1.692 and
1.903, so tokens a step did not fall after token 512 in this one response
(described). Not checked: that the pilot's first 512 tokens were Phase H's
text, since the pilot keeps a sha256 of the whole text only, and the rate,
since it keeps no time; it is one prompt and one request an arm, on the old
file. Phase H's lower gain at the cap was measured between prompts:
`spec-mtpe-n2-pr33778` over `baseline-pr33778`, geometric means of per-request
ratios, was 1.3146 over the 53 prompts at which both reached the cap and
1.4778 over the 44 at which both stopped before it. None of its requests was
streamed, so it holds no rate within a response, and the prompts that reached
the cap are also those whose responses ran longest; how much of the difference
is the kind of prompt and how much the position in a response is what question
2 asks. On the new file Phase M measured the same between prompts: MTP's gain
at depths 1 to 4 was 1.2518, 1.3560, 1.3399, 1.3100 over the long set and
1.3203, 1.5195, 1.5793, 1.5887 over the other 49 prompts. The model's windows
(prediction 5) take the cache's growth alone.

A prediction is not scored when a comparison it uses is not judged or gives no
verdict, or when it involves an arm that fails the crash rule, with one
exception: in a run without verdicts prediction 1 alone is scored, on the
known negative's interval, when the known negative was judged and the run's
prompt file, build and model file are the registered ones.

**Size and precision.** Phase M's terms by prompt and block on the new file
stand for this run's; the known negative takes those of Phase M's depth-2 arms
of the two files, whose texts were the same in every pair. The prompt term
dominates every MTP comparison, so blocks buy little. At six blocks: the known
negative's 90 % half-width is 0.21 % (0.13 % with Phase M's two baselines'
terms); the positive control's 98.75 % half-widths are 1.44 %, 3.04 %, 4.35 %
and 5.35 % at depths 1 to 4; depth 2 is shown more than 2 % slower than depth
1, 3 or 4 when its estimate is below about 0.9649, 0.9657, 0.9577 over the 100
prompts and 0.9575, 0.9598, 0.9459 over the long set, and is so shown with
probability 0.80 when its true ratio is 0.9590, 0.9601, 0.9490 and 0.9489,
0.9521, 0.9330; question 3's 98.75 % half-widths against Phase M, paired by
prompt with no prompt-by-run term, are 0.42 %, 0.46 %, 0.18 % and 0.19 %.
Question 2's 99.38 % half-widths rest on stand-ins, its terms taken as twice
those of the long set's positive control (upper) or the same with no prompt
term (lower): with 20 prompts, 0.68 % to 5.79 % at depth 1, 0.76 % to 12.85 %
at depth 2, 0.36 % to 18.03 % at depth 3 and 0.35 % to 22.82 % at depth 4;
with 51, 0.67 % to 3.35 % at depth 1, 0.75 % to 7.29 % at depth 2, 0.33 % to
10.13 % at depth 3 and 0.31 % to 12.70 % at depth 4.

**Cost.** 3,600 requests: 8.35 h (scenario a) to 9.72 h (c) if every response
Phase M cut runs to 2,048 tokens, and 2.83 h if none runs past 512, from Phase
M's rates and Phase H's 18.1 s an arm-run and 0.116 s a request beyond
decoding: up to about 10 h. The pilot, crashes and retries add to it, and so
may loading the file from disk: Phase M's square ran 8.1 h against an estimate
of 7.67 to 7.97 h that left it out. No crash is planned for: Phase M's 10,000
requests had none.

**Load pilot.** Before the run, with both clock offsets at 0 as "Stock clocks"
says, `D_PILOT=load-i1` starts each of the six arms once with the run's argv
and request bodies, warms it up and sends the first two prompts, the first of
them in the long set. A check then confirms what Phase H's control confirmed
(each server's commit, the libraries' sha256, the MTP arms' logged `n_max`,
`n_min`, `p_min` and `backend_sampling`, a baseline that drafts nothing, peak
memory at least 512 MiB under the 24,123 MiB CUDA reports, and stock clocks);
that each server's log names the new file and each MTP server creates its
draft context against it, as Phase M's pilot checked; that each streamed
request meets "Rules": its closing events in order, the fields of every chunk
that carries `timings`, no counter falling, only the chunks named there
without `timings`, and the final `predicted_n` equal to the usage's
`completion_tokens`; and that a window's end can be placed at every window the
response reaches. The runner checks the stream as it reads it and the pilot
keeps counts and the checks' outcomes, not the timings, so that nothing from
which a decode rate could be derived is kept. Whether the streamed and
non-streamed depth-2 responses have the same text is recorded. A failed check
is a fault of the harness, the build or the file: it is repaired and the pilot
run again; the pilot changes nothing else. The pilot
`results/pilot/iload_20261210_001039` ran the old file and the four arms
registered before this revision, so it does not let this run start: a new
pilot on the new file is required. The run accepts a pilot of its own commit,
or of an ancestor whose tree differs from the run's in this file alone.

**What the harness must do.** Written out in `bench/I_HARNESS.md` before any
of it is changed, as the first harness was:

- run the six arms in one 6 x 6 Williams square of six blocks shuffled with
  seed 20261222, each with `-m` naming the new file and Phase M's argv at its
  depth, the two depth-2 arms with the same argv, and `LOAD_I1` the same arms;
- `bench/retest_runner.py` resolving `-mtp1207` and `-nostream` together under
  Phase I's settings, `-nostream` outermost, an arm's file and its stream read
  from its name;
- send `max_tokens` 2048 and the streamed and non-streamed bodies of
  "Requests"; read each streamed response as server-sent events, skipping
  comment lines, rebuilding the reasoning and answer text, and keep for each
  request the end of every step with its counters, the chunks with and without
  `timings`, the tokens without a chunk of their own, the closing events'
  fields and the client's receive time of each kept chunk, the client on vCPUs
  8 to 10; place the window ends, count those placed late, and compute window
  rates and tokens a step; treat a request as answered at `data: [DONE]` for
  the hang, and refuse one whose stream breaks "Rules", as the harness does
  now;
- with `D_RUN=i1` and `D_PILOT=load-i1`, read the prompt file's sha256, the
  record's sha256, the hang, and the new file's path, sha256 and size from
  this section alone, the last as m1 reads them from Phase M's, and check both
  files against their sha256 before a pilot or a run;
- refuse a request whose server log does not name the new file;
- `bench/d_argv_check.py --i1` and `analysis/d_report.py`'s `RUNS["i1"]` for
  the six arms, the new file, the six blocks and the seed;
- `bench/i_control.py` for the six arms, with the pilot's checks above kept
  without timings and Phase M's checks of the file: each server's log names it
  and each MTP server's draft context (`mtp_draft_model`) is it; a pilot on
  the old file refused;
- `analysis/i_report.py`: this revision's families, levels, rule, decision
  with its file, predictions and described items; four of the six blocks a
  prompt, in place of three of four; no verdicts from a run whose model file's
  sha256 differs from the one above or whose server log, or MTP draft context,
  names another file; question 3 read against `results/m1_20261210_164550` in
  place of Phase H's run; the crash rule against `baseline-pr33778-mtp1207`;
  the registered numbers read from this revision's sentences; and each new
  guard with a mutation the suite kills.

**Not in this phase.** The old file, which this run does not measure (a
setting of depth 1 runs on it, as Phase M decided); the stock build; depths
above 4; thinking off; requests in flight; long prompts; responses past 2,048
tokens; streaming's cost on the baseline, which the known negative does not
measure; the card with its clock offsets.

### Phase I results, 2026-12-12

Run `results/i1_20261212_075103`, on main at 574d16b, after the load pilot
`results/pilot/iload_20261212_072020` on the same commit and the new file,
which the driver's control accepted (`i_control_check.txt`). The driver
started at 07:51 on 2026-12-12, the square ran from 08:15:59 to 13:27:05
(18,666 s, or 5.2 h, against the 8.35 to 9.72 h of "Cost" if every response
Phase M cut at 512 tokens ran on to 2,048, and 2.83 h if none ran past 512),
and the driver wrote `RUN_COMPLETE` at 13:27:07. Report:
`analysis/i_report_i1_20261212_075103.md` (`analysis/i_report.py`, which
reproduces it byte for byte from the run's directory). The run gives verdicts.

The square was shorter than "Cost" because far fewer responses ran to 2,048
tokens than it took: of each arm's 600 responses, 156 to 168 reached 1,024
tokens and 36 to 60 reached 2,048, while "Cost" took every response Phase M
cut at 512 tokens to run on to 2,048, and on the new file Phase M had cut
every response to the long set's 51 prompts at the baseline and depths 1 to 3.

Before the square the driver checked the old file's two splits and the new
first split against their sha256, and found the new directory's second split
to be the old one's file (`m_models_check.txt`). The card ran at stock clocks
throughout. The driver read the offsets as 100 and 800, set both to 0, read
back 0 and 0, recorded maximum clocks of 2,130 and 9,751 MHz and passed
`bench/gpu_state.sh --expect-zeroed 2130,9751`; at the end it restored +100
and +800, read them back and passed `--expect` (`offsets.txt`).

**Requests and crashes.** 3,600 of 3,600 requests counted: six arms, six
blocks, 100 prompts. Every request counted at its first attempt, so both retry
rounds had nothing to send, and no prompt was left out by the 32-token or
ending rule. No server crashed and nothing hung: no P, D or O crash in any
arm, and `kernel.log` holds no Xid line ("-- No entries --"). The crash rule
finds none of the five MTP arms failing (each 0 own crashes against its
baseline's 0, p 1.0000). The 17 prompts processed in a piece of 150 to 340
tokens were answered in all 612 of their requests.

**The families** (ratios over whole responses but in questions 2 and 3; six
blocks in every row; 90 % interval for the known negative, 98.75 % for the
positive control, 96.67 % for question 1, whose upper end is the registered
one-sided 98.33 % bound, 99.38 % for question 2, Phase M's 99 % and 97.50 %
for question 3(a), and 98.75 % for question 3(b); "prompts" counts those
kept):

| family | comparison | prompts | ratio | interval | verdict |
|---|---|---|---|---|---|
| known negative | depth 2 streamed against not streamed | 100 | 0.9989 | 0.9981 to 0.9996 | within 0.99 to 1.01 |
| positive control | depth 1 against no speculation | 100 | 1.2868 | 1.2699 to 1.3040 | faster; eligible |
| positive control | depth 2 against no speculation | 100 | 1.4392 | 1.3999 to 1.4796 | faster; eligible |
| positive control | depth 3 against no speculation | 100 | 1.4550 | 1.3980 to 1.5142 | faster; eligible |
| positive control | depth 4 against no speculation | 100 | 1.4393 | 1.3691 to 1.5131 | faster; eligible |
| question 1 | depth 2 against depth 1, the 100 prompts | 100 | 1.1184 | 1.1032 to 1.1339 | not shown more than 2 % slower |
| question 1 | depth 2 against depth 1, the long set | 51 | 1.0872 | 1.0661 to 1.1087 | not shown more than 2 % slower |
| question 1 | depth 2 against depth 3, the 100 prompts | 100 | 0.9892 | 0.9762 to 1.0023 | not shown more than 2 % slower |
| question 1 | depth 2 against depth 3, the long set | 51 | 1.0145 | 0.9979 to 1.0314 | not shown more than 2 % slower |
| question 1 | depth 2 against depth 4, the 100 prompts | 100 | 0.9999 | 0.9792 to 1.0211 | not shown more than 2 % slower |
| question 1 | depth 2 against depth 4, the long set | 51 | 1.0432 | 1.0133 to 1.0740 | not shown more than 2 % slower |
| question 2 | depth 1, window 2 over window 1 | 23 | 0.9951 | 0.9783 to 1.0122 | neither shown |
| question 2 | depth 1, window 3 over window 1 | 8 | 0.9899 | 0.9520 to 1.0292 | not judged: 8 prompts, fewer than 20 |
| question 2 | depth 2, window 2 over window 1 | 24 | 1.0007 | 0.9628 to 1.0401 | neither shown |
| question 2 | depth 2, window 3 over window 1 | 6 | 1.0207 | 0.9833 to 1.0596 | not judged: 6 prompts, fewer than 20 |
| question 2 | depth 3, window 2 over window 1 | 21 | 0.9902 | 0.9262 to 1.0586 | neither shown |
| question 2 | depth 3, window 3 over window 1 | 6 | 1.0092 | 0.8703 to 1.1703 | not judged: 6 prompts, fewer than 20 |
| question 2 | depth 4, window 2 over window 1 | 23 | 0.9854 | 0.9159 to 1.0602 | neither shown |
| question 2 | depth 4, window 3 over window 1 | 6 | 1.0215 | 0.9230 to 1.1306 | not judged: 6 prompts, fewer than 20 |
| question 3(a) | window 1, depth 1 against no speculation: faster | 100 | 1.2869 | 1.2685 to 1.3057 | recurs |
| question 3(a) | window 1, depth 1 against no speculation: eligible | 100 | 1.2869 | 1.2685 to 1.3057 | recurs |
| question 3(a) | window 1, depth 2 against no speculation: faster | 100 | 1.4384 | 1.3950 to 1.4832 | recurs |
| question 3(a) | window 1, depth 2 against no speculation: eligible | 100 | 1.4384 | 1.3950 to 1.4832 | recurs |
| question 3(a) | window 1, depth 3 against no speculation: faster | 100 | 1.4551 | 1.3926 to 1.5203 | recurs |
| question 3(a) | window 1, depth 3 against no speculation: eligible | 100 | 1.4551 | 1.3926 to 1.5203 | recurs |
| question 3(a) | window 1, depth 4 against no speculation: faster | 100 | 1.4450 | 1.3698 to 1.5244 | recurs |
| question 3(a) | window 1, depth 4 against no speculation: eligible | 100 | 1.4450 | 1.3698 to 1.5244 | recurs |
| question 3(a) | window 1, depth 1 against depth 3: more than 2 % slower | 100 | 0.8845 | 0.8610 to 0.9085 | recurs |
| question 3(a) | window 1, depth 2 against depth 3: not more than 2 % slower | 100 | 0.9886 | 0.9735 to 1.0039 | recurs |
| question 3(a) | window 1, depth 4 against depth 3: not more than 2 % slower | 100 | 0.9931 | 0.9762 to 1.0102 | recurs |
| question 3(b) | window 1, depth 1 against no speculation, this run over Phase M | 100 | 1.0016 | 0.9987 to 1.0044 | no difference shown |
| question 3(b) | window 1, depth 2 against no speculation, this run over Phase M | 100 | 1.0032 | 1.0000 to 1.0065 | no difference shown |
| question 3(b) | window 1, depth 3 against no speculation, this run over Phase M | 100 | 1.0019 | 1.0002 to 1.0037 | differs from Phase M |
| question 3(b) | window 1, depth 4 against no speculation, this run over Phase M | 100 | 1.0036 | 1.0007 to 1.0065 | differs from Phase M |

The known negative held: streamed against not streamed, the depth-2 server's
90 % interval, 0.9981 to 0.9996, lies within 0.99 to 1.01, and the two depth-2
arms gave the same text in all 600 request pairs (described, not judged). Each
streamed MTP arm was faster than no speculation over whole responses, and each
depth eligible, its lower bound above 1.01.

**Question 1.** Depth 2 was not shown more than 2 % slower than depth 1, 3 or
4 on either set: the upper ends of its intervals against them were 1.1339,
1.0023 and 1.0211 over the 100 prompts and 1.1087, 1.0314 and 1.0740 over the
long set, each above 0.98. No alternative passes, and question 1 leaves depth
2 where it is. Over the 100 prompts depth 3 had the highest estimate against
no speculation, 1.4550, and depth 2 ran at 0.9892 of it; over the long set
depth 2's estimate was above each alternative's, at 1.0872, 1.0145 and 1.0432
of depths 1, 3 and 4.

**Question 2.** In window 2, tokens 513 to 1,024, MTP's gain over no
speculation against window 1 was 0.9951, 1.0007, 0.9902 and 0.9854 at depths 1
to 4, over 23, 24, 21 and 23 prompts, and at no depth was a fall or a rise
shown. Window 3, tokens 1,025 to 2,048, was not judged at any depth: 8, 6, 6
and 6 prompts had pairs that reached 2,048 tokens in at least four of the six
blocks, fewer than the 20 a window comparison needs. Question 2 is therefore
answered only up to 1,024 tokens, and only on the prompts whose responses ran
that long, which is what Phase H's prompts give.

**Question 3.** On window 1, all eleven of Phase M's verdicts recur: each
depth faster than no speculation and eligible, and against depth 3, Phase M's
reference, depth 1 more than 2 % slower and depths 2 and 4 not. Against Phase
M's run, window 1 differs at depths 3 and 4, at 1.0019 and 1.0036 of Phase M's
ratio, and no difference is shown at depths 1 and 2, at 1.0016 and 1.0032. The
registration expected a difference most likely at depths 3 and 4, where the
step that generates token 512 may add up to the depth's tokens to window 1
while Phase M's server shortened its drafts near the cap; the session and
streaming are its other two sources, and the design does not separate them.

**Decision.** The known negative held and every streamed MTP arm was shown
faster than no speculation, so the rule applies, and neither depth-2 arm fails
the crash rule. No alternative passes question 1, so D is depth 2, and depth 2
is eligible: later phases keep the new file at depth 2, for one request at a
time, with thinking on, on prompts below 65,536 tokens, on the #33778 build;
responses past 2,048 tokens were not measured. Requests of 65,536 tokens or
more, and phases with thinking off or requests in flight, keep what Phase M
decided for them, the old file at depth 1; this run changes nothing there.
Questions 2 and 3 change nothing. The decision was measured with the card at
stock clocks.

**Predictions.**

| prediction | result |
|---|---|
| 1. the known negative's 90 % interval within 0.99 to 1.01 | hit: 0.9989, 0.9981 to 0.9996 |
| 2. each of the four streamed MTP arms faster than the baseline over whole responses, and eligible | hit |
| 3. over whole responses, rounded to two decimals: over the baseline, depth 1 1.17 to 1.28, depth 2 1.25 to 1.43, depth 3 1.28 to 1.45, depth 4 1.29 to 1.44; depth 2 over depth 1, 3 and 4, 1.07 to 1.12, 0.98 to 0.99, 0.97 to 1.00 over the 100 prompts and 1.02 to 1.08, 1.00 to 1.01, 1.00 to 1.03 over the long set | miss: 1.29, 1.44, 1.45, 1.44; 1.12, 0.99, 1.00; 1.09, 1.01, 1.04 |
| 4. depth 2 not shown more than 2 % slower than depth 1, 3 or 4 on either set, so no alternative passes and the depth stays at 2 | hit |
| 5. MTP's gain in windows 2 and 3 against window 1 rounds to 0.99 to 1.01 at each of depths 1 to 4 | not scored: window 3 not judged at any depth |
| 6. on window 1, depths 1 to 4 over the baseline round to 1.28, 1.43, 1.45 and 1.44, as in Phase M; Phase M's verdicts recur; for no depth is window 1 shown to differ from Phase M | miss: 1.29, 1.44, 1.46, 1.45; all eleven verdicts recur; depths 3 and 4 differ from Phase M |

Prediction 3 missed at four of its ten figures, each 0.01 above its range:
depth 1 over the baseline at 1.29 (1.17 to 1.28), depth 2 over the baseline at
1.44 (1.25 to 1.43), depth 2 over depth 1 on the long set at 1.09 (1.02 to
1.08) and depth 2 over depth 4 on the long set at 1.04 (1.00 to 1.03); the
other six were in their ranges. Prediction 6 missed in two ways: each depth's
window-1 ratio, 1.2869, 1.4384, 1.4551 and 1.4450, rounded to 1.29, 1.44, 1.46
and 1.45, 0.01 above the 1.28, 1.43, 1.45 and 1.44 predicted from Phase M, and
window 1 differed from Phase M at depths 3 and 4; Phase M's verdicts recurred.
Prediction 5 was not scored, since window 3 was not judged at any depth.

**Described, not judged.** The known negative over the long set was 0.9992 (90
%: 0.9983 to 1.0000), and over the 36 request pairs that reached 2,048 tokens
0.9991 (0.9984 to 0.9998). By window, tokens a step and rates fell after
window 1 at every depth, and more at the deeper depths: tokens a step in
windows 1, 2 and 3 were 1.794, 1.691 and 1.697 at depth 1, 2.371, 2.085 and
2.108 at depth 2, 2.788, 2.399 and 2.470 at depth 3 and 3.091, 2.551 and 2.449
at depth 4, and the median rates 158.9, 148.5 and 146.9 tok/s at depth 1,
178.3, 157.6 and 156.4 tok/s at depth 2, 177.6, 152.9 and 155.0 tok/s at depth
3 and 177.8, 145.9 and 141.3 tok/s at depth 4, against 123.0, 121.8 and 120.6
without speculation. Window 1 holds every response and windows 2 and 3 only
those that ran that far (156 to 168 and 36 to 60 of each arm's 600), so these
compare different requests and are confounded with the kind of prompt, as the
registration says of differences between prompts. Between requests in the same
way, depth 2 against depths 3 and 4 was 0.9886 and 0.9954 in window 1, 1.0400
and 1.0791 in window 2 and 1.0268 and 1.0918 in window 3, and against depth 1
1.1177, 1.0598 and 1.0684: the deeper depths lost ground to depth 2 after
window 1. Weighted by tokens (each arm's tokens over its decode time, summed
over prompts), depths 1 to 4 ran at 1.2555, 1.3605, 1.3473 and 1.2954 of no
speculation, depth 2 at 1.0836, 1.0098 and 1.0502 of depths 1, 3 and 4, and
streamed at 0.9991 of not streamed. Of each arm's responses, 12 to 24 reached
2,048 tokens with no answer text. By kind of prompt (geometric means of
per-request ratios), on closed questions, code, maths and summarisation the
rate against no speculation rose at every depth from 1 to 4, from 1.3144,
1.3763, 1.3731 and 1.2956 at depth 1 to 1.5819, 1.8702, 1.8214 and 1.5301 at
depth 4, and depth 2 over depth 3 was 0.9722, 0.9220, 0.9324 and 0.9771; on
brainstorming, classification, creative writing and general questions it was
highest at depth 2, 1.2686, 1.4347, 1.2725 and 1.2961, and depth 2 over depth
3 was 1.0194, 1.0314, 1.0459 and 1.0315; and on information extraction and
open questions at depth 3, 1.5450 and 1.3886, and depth 2 over depth 3 was
0.9684 and 0.9997. Of the window ends, 6 of the baseline's 318 in window 1
were placed late, and none at any depth with MTP; in the median request of
every streamed arm the client's span between the first and last step ends was
the server's (1.0000). In decode windows the card ran at a mean SM clock of
1,920 to 1,921 MHz in every arm, at 352 W without speculation and at 359 to
385 W with it, the power cap reached in 56 to 303 of an MTP arm's samples.

### Erratum to Phase I's results: what the windows compare, 2026-12-15

The results above say, among what was described and not judged, that "the
deeper depths lost ground to depth 2 after window 1". The figures behind it
compare different prompts: window 1 holds every response, window 2 only those
that reached 1,024 tokens. Within the same prompts, on the 21 prompts at which
depths 2 and 3 both reached 1,024 tokens in every block, depth 2 against depth
3 was 1.0385 in window 1 and 1.0400 in window 2, a change of 1.0014 (95 %:
0.9652 to 1.0390), and on the 23 prompts at which depths 2 and 4 both reached
1,024 tokens in every block, depth 2 against depth 4 was 1.0485 in window 1
and 1.0791 in window 2, a change of 1.0292 (95 %: 0.9862 to 1.0741); neither
change was shown. Depth 2's tokens a step in the first of those sets of
responses went from 2.106 to 2.077, the mean over requests (the windows of
`bench/i_stream.py`). So the change between windows quoted there is one of
prompts, not shown to be one of the position in a response. No verdict
changes; `analysis/disclosures.py` prints these figures from the run.

## Phase M: the MTP head of 2026-12-07 against the earlier one

Registered 2026-12-10, after Phase H's results and Phase I's registration, and
before any Phase M data: no Phase M run or pilot had taken place when this was
first committed. One smoke test of the new head ran before it, on two prompts
outside Phase H's set ("The smoke test", below); it is not Phase M data. The
harness is written after this text; what it must do is listed under "What the
harness must do". Every planning figure below is printed by
`analysis/m_predictions.py`, whose output is
`analysis/m_predictions_output.md`; other numbers are cited where they appear.
Any later revision is listed at the end of this section with what had run by
then.

**Why.** On 2026-12-07 Qwen published new weights for Qwen4-35B-A3B's MTP
layer, and unsloth published new GGUF files: commit
9bf175881f7277a5721b020e78d42b0983b07cb1 of `unsloth/Qwen4-35B-A3B-GGUF`
changed the first of UD-IQ4_XS's two files and left the second as it was.
Every phase so far ran revision 85a51187d937d87d799be9a10fa30732ee31432c
("Host and build"). unsloth's `MTP/README.md` at that commit reports, on one
B200 with UD-Q4_K_XL and three draft tokens, shares of steps accepting draft
positions 1, 2 and 3 of 0.87, 0.49 and 0.16 with the earlier head and 0.85,
0.68 and 0.54 with the new one, a mean accepted length from 2.51 to 3.07 and a
rate from 192.1 to 220.8 tokens/s, and says the gain comes from draft tokens 2
and 3. A post the user shared, without a link, says that with the new head
depth 2 is "the sweet spot" and that "3 or 4 are slower". Phase H chose depth
2 on the #33778 build with the earlier head.

**Questions.** On the #33778 build, one request at a time, thinking on, on
Phase H's prompts: (1) does the new head change the decode rate against the
earlier head at the same depth, at depths 1, 2 and 3; (2) which depth of 1 to
5 Phase A's rule chooses with the new head; (3) do the two files decode alike
without MTP (the known negative); (4) do the post's claim and unsloth's
account by position hold, each scored as a prediction stated below. The
answers decide which file and depth later phases use (Decision).

**The two files.** The old file is the registered one: revision
85a51187d937d87d799be9a10fa30732ee31432c,
`models/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf`, 20,516,282,464
bytes, sha256
513d029c8c267ee07c9d6742dd9958629bb73d4046604524ce3a6734b813120c, with its
second file, 11,520,258,240 bytes, sha256
419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4. The new file
is revision 9bf175881f7277a5721b020e78d42b0983b07cb1's first file,
`models/UD-IQ4_XS-mtp1207/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf`, sha256
`9ac1d6d207656af457571f7acd06896f0af1a71c40cd14ea1c99d2c1d2bd1832`,
20,516,282,464 bytes. Hugging Face's listing gives that revision's second file
the same size and sha256 as the old revision's, 11,520,258,240 bytes, sha256
419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4, and the new
directory holds it as a hard link to the old one, one inode. The listings of
both revisions and the link are in the record below.

The new file was not downloaded whole. It was built here from the old one: the
bytes [19155584096, 19749470304), which hold the 30 tensors of `blk.40`, the
MTP layer, and no other tensor, were replaced by the same range fetched at
9bf17588 (`analysis/diag/mtp_verify.py`, whose record is
`docs/weights/UD-IQ4_XS-mtp1207.mtp_verify.json`). The header, bytes [0,
11006560), is the same at both revisions, so every tensor has the same name,
type, shape and offset in both files; all 30 tensors of the layer changed; and
the built file's sha256 is the LFS oid Hugging Face records for the file at
9bf17588. The new file is therefore the old one outside the MTP layer, byte
for byte. Without MTP the server creates no draft context, the one that
evaluates the layer (the smoke test's baseline logs have no `creating MTP
draft context` line), so the two files' baselines should decode the same model
the same way; the known negative tests that.

**Build.** The #33778 build alone, as Phase H registered it: its record is
`docs/builds/a274a3948-pr33778.PROVENANCE.txt` (sha256
cb2791b91d8e790857fedbbc6a841d125e950688bf8b3e1f4c3537d41e9edf48), its commit
5ad48a0798b5a832a1b480b0031ab4efa3784f65 and its tree
7e0431bce466f98658f06a81b64d7fea40fdebcf; the driver checks the clone's tree
and status, the libraries' sha256 and the binary's version line as it did for
Phase H, and every arm-run's server log must name commit 5ad48a079. The stock
build is not run.

**Arms.** Ten, in one 10 x 10 Williams square, ten blocks, row order shuffled
with seed 20261220. On the old file: `baseline-pr33778`,
`spec-mtpe-n1-pr33778` and `spec-mtpe-n2-pr33778`, Phase H's three arms of the
#33778 build, unchanged, and `spec-mtpe-n3-pr33778`. On the new file:
`baseline-pr33778-mtp1207` and `spec-mtpe-nN-pr33778-mtp1207` for N = 1, 2, 3,
4 and 5. The server is Phase H's, Phase A's with Phase E's flags: q8_0 K/V,
`-c 16384`, one slot, the default `-ub`. An arm's argv is that of Phase H's
arm of the #33778 build at its depth, with `-m` naming its file; at depths 3
to 5 it is Phase H's depth-2 argv with `--spec-draft-n-max` 3, 4 or 5; nothing
else differs. Driver `bench/run_d.sh` with `D_RUN=m1`; report
`analysis/m_report.py`.

Why these ten. The old file runs at depth 1 because later phases keep depth 1
for thinking off, requests in flight and prompts of 65,536 tokens or more
(Phases E and G), and whether those settings move to the new file turns on the
head's effect at depth 1 (Decision). It runs at depth 3 because the smoke test
showed the new head's largest gain there, and unsloth's figures are for three
draft tokens. It does not run at depth 4: Phase A and A2 put the old head's
depth 4 below its depth 3, and its depth 3 below its depth 2 (depth 2 over
depth 3 1.0813, the two sessions' mean). The new file runs at depths 1 to 5:
the model below puts its fastest depth at 3 or 4, and a depth rule can choose
a depth only from those it runs: with depth 4 the rule sees past 3, and with
depth 5 it sees past 4 if depth 4 is faster than depth 3. Depths 4 and 5 also
test the post's "3 or 4 are slower". The runner's Williams square has one
block for each arm, two for each when the number of arms is odd, and refuses a
truncated square, so nine arms would take eighteen blocks (12.61 to 12.92 h)
and ten take ten.

**Stock clocks.** As in Phases G, H and I: both clock offsets at 0 for the
load pilot and the run, set, read back, checked and restored as Phase G's
"Clock state" says.

**Prompts and requests.** `bench/prompts/h_prompts.jsonl`, sha256
`dd35b1ef2d325a3a9289d19b78c52b6e508d57673f9b997abeb7af1ed8b32a04`, Phase H's
100 prompts, sent in the file's order with Phase H's system message. Phase H's
request body: temperature 0, seed 42, thinking at the template's default,
`max_tokens` 512, no `logprobs`, `cache_prompt` false, not streamed, one
request at a time after a warm-up.

**The smoke test.** `analysis/diag/m_smoke.py`, run on 2026-12-10 before this
text; its rows and the eight server logs are in
`results/pilot/msmoke_20261210`. On the #33778 build with Phase H's argv
(`-m`, the port and `--spec-draft-n-max` changed), it started a baseline and
depths 1, 2 and 3 on each file, the old file's four servers first, and sent
each server a short warm-up and then two prompts that are not in Phase H's set
(a proof and a code task), 512 tokens, greedy, not streamed. In tokens a
second (proof / code): old baseline 129.25 / 129.13 and new 127.30 / 128.16,
the same texts; old depth 1 159.52 / 160.09, depth 2 163.32 / 168.87, depth 3
156.03 / 164.95; new depth 1 156.54 / 159.01, depth 2 165.67 / 168.64, depth 3
171.29 / 184.34. New over old, geometric means over the two prompts, tokens a
step was 0.9933 at depth 1, 1.0081 at depth 2 and 1.1156 at depth 3, and the
rate 0.9873, 1.0065 and 1.1076. The new baseline ran at 0.9887 of the old
one's rate. The new file's servers ran after the old file's, but nothing
tested whether that order caused the difference, and its cause is not known;
the rates of the new file's servers may carry it, while tokens a step, a
count, does not, and nor does a difference in differences, which divides each
file's MTP server by the same file's baseline: 0.9986 at depth 1, 1.0180 at
depth 2 and 1.1203 at depth 3. Share of steps accepting each position, old /
new, mean of the two requests: depth 2 0.768 / 0.697 and 0.351 / 0.440; depth
3 0.808 / 0.730, 0.405 / 0.510 and 0.137 / 0.378. At each depth the two heads
gave the same text for both prompts; each MTP text left its file's baseline
text at character 154 to 358, as in earlier phases. Two prompts and one
request each: this is a check that the build loads and runs the new head, and
an input to the model below, not a measurement of Phase M's questions.

**Rules.** Phase H's "Rules" apply, with its resume, retry rounds, crash
classes P, D and O and crash rule, each MTP arm tested against its own file's
baseline, with these changes:

- A request's server must name its own build's commit, have its own build's
  libraries and name its arm's file as the model it loads.
- A request unanswered within 120 s while its server lives is a hang, the same
  rule as Phase H's.
- A prompt is left out of every comparison if any counted request for it fails
  Phase A's 32-token or ending rule. A comparison needs, for each prompt kept,
  four of the ten blocks in which both of its requests counted (for the head
  and the switch, all four); with more than ten of the 100 prompts left out or
  short of blocks it is not judged.

No verdict is computed from a run without `RUN_COMPLETE`, a pilot, a manifest
of the square or a retry that differs from the registered one, a prompt file
whose sha256 differs from the one above, a build whose tree or libraries
differ from its record, or a model file whose sha256 differs from the one
above. A known negative that fails withholds less (Analysis).

**Analysis.** Rate: `predicted_n / predicted_ms` per request, as in Phase A.
Tokens a step: (n - 1) / (n - 1 - accepted) per request, as in Phase H. Each
comparison is Phase H's estimator: the log ratio of two arms' requests for a
prompt in one block, averaged over the blocks where both counted and then over
prompts, with Phase A's prompt and block terms and Welch-Satterthwaite degrees
of freedom. Families, Bonferroni within each over its comparisons, as in
Phases A, H and I. No correction is made across families: each answers its own
question and is read alone, and the decision reads each family for its own
part, as Phase H's decision did.

- **Known negative:** `baseline-pr33778-mtp1207` against `baseline-pr33778`,
  in two parts. Rate: per block over prompts, as Phase A's noise floor, the
  90 % interval must lie within 0.99 to 1.01. Text: every prompt is read,
  including one left out of the comparisons by the 32-token or ending rule,
  and a prompt is judged when both baselines counted in at least four of the
  same blocks; its two baselines differ when their texts differ in every such
  block, and the part holds when no judged prompt's do. A difference between
  the files is deterministic under greedy decoding and would recur in every
  block, while a difference that comes and goes is the server's own. Phase H's
  two builds, at stock clocks as here, gave the same text in all 600 baseline
  pairs; Phase A's two identical servers, with the clock offsets, in 198 of
  200 pairs and A2's in 239 of 240, a rate at which about 6.8 pairs in 1,000
  would differ by chance. Requiring a majority of blocks instead of all would
  count such chance differences that happen to cluster. Differences in some
  blocks only are described, beside each baseline's own agreement with itself
  across blocks. If the text part fails, or the known negative is not judged,
  the files are not shown to decode the main model alike: the head and the
  switch give no verdicts, and the decision is the one taken without verdicts
  (Decision); the comparisons within the new file (the positive control, the
  choice and the post's claim) are still judged. If the rate part fails alone,
  nothing is withheld: the head, the switch and the move of the depth-1
  settings are each judged with the guard (Decision), as they are when the
  rate part holds; the offset is reported.
- **Positive control and eligibility:** each `spec-mtpe-nN-pr33778-mtp1207`
  against `baseline-pr33778-mtp1207`, 99 % (Bonferroni over five depths). An
  arm is faster when the interval lies above 1; a depth is eligible when its
  lower bound is above 1.01.
- **The head:** Phase H's difference in differences. At depth N, per prompt
  and block, the log ratio of `spec-mtpe-nN-pr33778-mtp1207` to
  `baseline-pr33778-mtp1207` less that of `spec-mtpe-nN-pr33778` to
  `baseline-pr33778`, decode rate, for N = 1, 2 and 3, 98.33 % (Bonferroni
  over three depths), with the guard (Decision): faster, slower, or not shown
  either way; the interval as estimated is described. The known negative's
  margin, 1 %, is about the size of the effect predicted at depth 1, so a
  file-level offset the known negative passes could alone decide a verdict arm
  against arm; the difference in differences largely cancels such an offset
  (one confined to the main model's forward pass cancels only in part, since
  an MTP step also spends time drafting), and also the order in which the
  square runs the two files' arms. Arm against arm is described. Whether the
  two heads' texts are the same at each depth is described, not required: in
  the smoke test they were, at depths 1 to 3. If texts differ, nothing is
  withheld, since each arm's rate is measured on its own text, as in every
  phase since A; the count of differing pairs, their first differing
  characters and the head over the prompts whose texts were the same in every
  block are reported.
- **The choice:** Phase A's rule among the new file's depths 1 to 5. The
  reference is the judged depth with the highest estimate against the new
  baseline; another depth is near it unless its ratio to the reference has a
  one-sided 98.75 % upper bound below 0.98 (Phase A's one-sided 95 % with
  Bonferroni over the other four depths, over the others judged when fewer
  are), that is, unless it is shown more than 2 % slower; the chosen depth is
  the smallest near one. A depth not judged, or whose arm fails the crash
  rule, takes no part. Phase H's choice was Bonferroni-corrected over its two
  builds; this one is made on one file, so no such correction applies.
- **The post's claim:** `spec-mtpe-nN-pr33778-mtp1207` for N = 3, 4 and 5
  against `spec-mtpe-n2-pr33778-mtp1207`, 98.33 % (Bonferroni over three):
  faster, slower, or not shown. The claim holds when depth 2 has the highest
  estimate of the five new depths and depths 3, 4 and 5 are all shown slower
  than it; it fails when any of them is shown faster; otherwise it is not
  settled.
- **The switch:** the new file's setting (Decision) against
  `spec-mtpe-n2-pr33778`, Phase H's setting, as a difference in differences
  like the head's: the setting's arm over `baseline-pr33778-mtp1207` against
  `spec-mtpe-n2-pr33778` over `baseline-pr33778`, 95 %; the new file is shown
  slower when the interval, moved by the guard (Decision), lies below 1. When
  the setting is no speculation its arm is the new baseline, so the switch
  compares no speculation with the old file's depth 2. An offset between the
  baselines cannot come from the files, which are the same outside a layer the
  baselines do not run. Arm against arm, with the head at depth 2 at the smoke
  test's tokens a step, 1.0081, baselines at true ratios 1.000, 0.995, 0.989
  would show the new file slower with probability 0.000, 0.000, 0.277; as a
  difference in differences, with what remains of the offset taken against the
  new file and before the guard, at most 0.000 at each of these offsets. The
  depth compared was chosen with this run's data, which favours the new file;
  the switch asks only whether it is shown slower.

**unsloth's account** is scored at depth 3, unsloth's three draft tokens, from
the share of steps accepting each draft position: Phase H's reading, the
unweighted mean over a depth's requests of each request's `acc per pos` line,
not the server's lifetime `#acc rate/pos` line; unsloth's own figures may be
pooled over steps. New against old, the account holds at position 1 if the
share moves by no more than 0.03 either way (unsloth's moved by 0.02), and at
positions 2 and 3 if each rises by more than 0.03. Nothing is decided on it.

Described, not judged: acceptance by draft position, tokens a step and the
step cost of every MTP arm; the old arms against the old baseline, and each of
Phase H's arms against Phase H's run (another session); the head arm against
arm and its effect on tokens a step; the switch arm against arm; the known
negative's offset; text identity and first differing characters, by depth, and
each baseline's agreement with itself across blocks; length ratios; every
comparison by kind; over only the prompts whose every request reached 512
tokens; without requests answered in a retry round; clocks and power in decode
windows; crashes by arm and class; every Xid line.

**Decision.** If no verdicts are computed, or the known negative's text part
fails or it is not judged, no decision is taken: later phases keep the old
file, with Phase H's setting (the #33778 build, depth 2) unless
`spec-mtpe-n2-pr33778` fails the crash rule, and then without speculation
until a registered rerun, and with depth 1 where they keep depth 1 unless
`spec-mtpe-n1-pr33778` fails the crash rule, and then without speculation
there until a registered rerun; in a run without `RUN_COMPLETE` the crash rule
is read from the arm-runs that completed. The README says why. Otherwise the
new file's setting is Phase A's decision on the choice: the chosen depth if it
is eligible, otherwise the smallest near depth that is eligible, otherwise no
speculation. Then, one rule in order, with the new setting's arm X and
`spec-mtpe-n2-pr33778` O:

- if X fails the crash rule: the old file at depth 2, or, if O fails it as
  well, the old file without speculation until a registered rerun;
- otherwise, if O fails the crash rule: the new file with its setting, the
  switch not read;
- otherwise: the new file with its setting, unless the switch shows it slower
  than the old file at depth 2 or is not judged; then the old file at depth 2.

The guard. Under this model, an offset between the baselines that lies only in
the main model's forward pass, a difference in differences cancels it only for
the part of a step spent there. With k the known negative's estimate (the new
baseline over the old), |log(1/c + k (1 - 1/c))| of it remains if the old
file's pass carries it, c the old arm's step cost, and |log(1/c + (1 - 1/c) /
k)| if the new file's does, c the new arm's. An arm's step cost is its mean
tokens a step over its counted requests of kept prompts, divided by its point
estimate against its own file's baseline; an arm without speculation keeps
none of an offset. k cannot tell which file's pass carries an offset, so r is
the larger of the two: for the head at depth N, with the two depth-N arms; for
the switch, with `spec-mtpe-n2-pr33778` as the old arm and the new setting's
arm as the new. Under this model the remainder can only favour the new file
when k is below 1, and only the old one when k is above 1. The head's verdicts
take r on that side: with k below 1 the head is shown faster only if its lower
end less r is above 1, and with k above 1 it is shown slower only if its upper
end plus r is below 1; its other verdicts come from the interval as estimated.
The two decisions take r on the old file's side whatever k is: the switch
shows the new file slower, and the head at depth 1 blocks the move of the
depth-1 settings, when the interval's upper end less r is below 1. A decision
moves later phases, and taking r on the remainder's side alone would let k
above 1 move the depth-1 settings to a new file truly at 0.9933 at depth 1
with probability 0.487 at k of 1/0.989 with none of the offset in the main
model's pass. This holds whether the known negative's rate part passes or
fails. With the planning step costs r is 0.14 % at depth 1, 0.20 % at depth 2
and 0.23 % at depth 3 for k of 0.995, and 0.31 %, 0.43 % and 0.52 % for 0.989.

Requests of 65,536 tokens or more keep Phase G's depth 1, and phases with
thinking off or requests in flight keep depth 1, as Phase E decided. They move
to the new file only if the later phases' setting is on the new file, the head
at depth 1 is judged and not shown slower with the guard, as the guard
paragraph defines for the move, and `spec-mtpe-n1-pr33778-mtp1207` does not
fail the crash rule. Otherwise they stay on the old file at depth 1, unless
`spec-mtpe-n1-pr33778` fails the crash rule; then they run without speculation
until a registered rerun, even if the new file's depth 1 passed: the head at
depth 1 is then not judged, and the move needs it. Both files are kept on
disk. The README says which file each setting runs on and why. The setting
applies to one request at a time, with thinking on, on prompts below 65,536
tokens, on the #33778 build, measured at stock clocks.

**What the outcome changes next.** Phase I's registration will be revised,
before any Phase I data and in a commit of its own, to run on the file chosen
here; if this phase's setting is depth 3 or more, Phase I's depth-2 arm
becomes that depth. Phase I's load pilot,
`results/pilot/iload_20261210_001039`, ran on the old file and its control
passed; no Phase I run has taken place. Phases J and K, drafted and not
merged, will use the file chosen here.

**Predictions.** From `analysis/m_predictions.py`, a derivation and not
evidence; the numbered list below is printed there word for word. The old
head's shares by position and step costs on these prompts are Phase H's at
depths 1 and 2 (0.815; 0.804 and 0.473; 1.393 and 1.644); at depth 3 the
shares continue with Phase A's conditional rate (0.291), and the costs at
depths 3 and 4 are 1.644 times Phase A's c(N) / c(2). Nothing has run depth 5:
its cost is modelled as Phase A's c(4) plus its last step. The two heads share
c(N): the header is the same, so the MTP graph is. The new head's shares are
the old ones times a factor for each position, from two sources: S, the smoke
test's at the same depth, and U, unsloth's (0.9770, 1.3878 and 3.3750). No
source has measured the new head at positions 4 and 5; there the model takes
the share before each times a conditional rate between Phase A's 0.201 and the
new head's own at position 3, so depths 4 and 5 are modelled only and not
predicted. In unsloth's table the rate rose by 0.69 of the mean accepted
length's rise, in logs, where a shared c(N) would give the same rise; in the
smoke test at depth 3 they were 1.1076 and 1.1156. The registered outcomes are
S's, measured on this card and file, and for the head those of every source
that bears on it, the smoke test's tokens a step (T) and difference in
differences (D) among them; U's, from another card and file, are given beside
them.

1. The known negative holds: its 90 % interval lies within 0.99 to 1.01, and
   no judged prompt's two baselines differ in text. At ten blocks it holds on
   rate with probability 1.000 if the true ratio is 1.000, 1.000 at 0.995 and
   0.000 at 0.989.
2. Every new MTP arm at depths 1 to 3 is faster than the new baseline and
   eligible. The old arms at depths 1 and 2 round to 1.30 and 1.39 over the
   old baseline, as in Phase H (scored on the point estimates).
3. Ratios to the new baseline, point estimates rounded to two decimals: depth
   1 1.29, depth 2 1.41 to 1.49, depth 3 1.44 to 1.55. Depths 4 and 5 are not
   predicted (modelled: 1.35 to 1.57 and 1.24 to 1.54).
4. The head, Phase H's difference in differences: at depth 1 it rounds to 0.99
   to 1.00, and whether it is shown slower is not predicted: U-low, U-high,
   S-low, S-high and T put it near 0.99, shown slower, and the smoke test's
   own difference in differences at 0.9986, not shown either way. At depth 2
   it rounds to 1.01 to 1.07 and at depth 3 to 1.12 to 1.20, each shown
   faster. At each depth the two heads' texts are the same in every pair
   (scored on the count).
5. Phase A's rule on the new head chooses depth 2 (scored on the depth chosen;
   the reference is reported, not scored). S gives it with probability 0.983,
   with depth 3 the reference; U gives depth 3.
6. The post's claim fails: depth 3 is shown faster than depth 2 (probability
   0.976 in S, 1.000 in U). Depths 4 and 5 against depth 2 are not predicted.
7. unsloth's account at depth 3 fails at position 1 (S: -0.077) and holds at
   positions 2 and 3 (+0.123 and +0.243), scored on the shares' point
   estimates; U's factors give -0.018, +0.183 and +0.327, where it holds at
   all three.
8. The switch does not show the new file slower (scored on the switch alone),
   so later phases use the new file at the depth the rule chooses. Whether the
   settings at depth 1 move to the new file is not predicted, since it turns
   on the head at depth 1 (prediction 4).

Prediction 1 may fail: in the smoke test the new baseline ran at 0.9887 of the
old one's rate, for a reason not known. Prediction 5 may fail: in S depth 3 is
the fastest by about 2 %, so depth 2 is chosen only because it is not shown
more than 2 % slower, at 0.9695 the estimate below which it would be; U puts
depth 3 well clear, and in the smoke test the new head's depth 3 ran at 1.063
of its depth 2's rate, against 1.021 in S. If this run's depth 3 over depth 2
is like the smoke test's, prediction 5 fails. Under the guard's model, with
|log k| equal to that at 1.000, 0.995, 0.992, 0.989, k below 1 and none of the
offset in the main model's pass (where the guard costs most): with the head at
depth 2 at the smoke test's tokens a step, 1.0081, the switch shows the new
file slower with probability 0.000, 0.000, 0.000, 0.000, where arm against arm
it would be 0.000, 0.000, 0.277 at 1.000, 0.995, 0.989; depth 2 and depth 3
are shown faster (prediction 4) with probability 1.000, 1.000, 1.000, 1.000
and 1.000, 1.000, 1.000, 1.000 in S, and 1.000, 1.000, 1.000, 1.000 and 1.000,
1.000, 1.000, 1.000 at the smoke test's difference in differences; with the
head at depth 1 at 0.9933, the depth-1 settings stay on the old file with
probability 0.986, 0.999, 1.000, 1.000. With k above 1 and none of the offset
in the pass, the depth-1 settings stay on the old file with probability 0.986,
0.999, 1.000, 1.000 and the switch shows the new file slower with probability
0.000, 0.000, 0.000, 0.000; with the whole of it in the pass, against the new
file, 0.986, 1.000, 1.000, 1.000 and 0.000, 0.000, 0.002, 0.044. A true head
of 1.000 with the whole remainder in its estimate is shown faster with
probability 0.007, 0.007, 0.007 at depths 1 to 3 with the guard, against
0.395, 0.342, 0.089 without it at k of 0.989; with k at 1/0.989 it is shown
slower with probability 0.007, 0.007, 0.007 with the guard and 0.395, 0.342,
0.089 without it. Predictions 4 and 7 rest on two smoke-test prompts.

Scoring. Prediction 2's old arms, prediction 4's texts and prediction 7 rest
on figures outside the families: they are scored on their stated point
estimates or counts, and are not scored only when an arm they involve fails
the crash rule or the run gives no verdicts. Every other prediction is not
scored when a comparison it uses is not judged or gives no verdict, or when it
involves an arm that fails the crash rule, with one exception: in a run
without verdicts prediction 1 alone is scored, on the known negative's
interval and texts, when the known negative was judged and the run's prompt
file, build and new file are the registered ones.

**Size and precision.** Phase H's terms by prompt and block stand for the
comparisons it ran on this build. The head arm against arm at depths 1 and 2
takes those of its #33778 arm against the stock arm at the same depth (E1 and
E2, a change of drafts at one depth with the text the same in every pair,
which is what the smoke test showed the new head to be), and the difference in
differences adds the two baselines' (K), as Phase H's planning did; the known
negative takes K. Comparisons with depth 3 or 4, which Phase H did not run,
take Phase A's and A2's terms, each multiplied by Phase H's over Phase A's for
depth 1 against depth 2 (whose prompt term is 1.40 times Phase A's); a
comparison with depth 5, which nothing has run, takes the same comparison with
depth 4 in its place. The head at depth 3 takes depth 2 against depth 3 so
scaled, a change of drafts by a whole depth, as its upper stand-in. The prompt
term dominates every MTP comparison, so blocks buy little: the ten the square
needs give nearly the half-widths Phase H's six would. At ten blocks: the
known negative's 90 % half-width is 0.05 %; the positive control's 99 %
half-widths are 1.40 %, 2.91 % and 3.77 % at depths 1 to 3, and 4.12 % at
depths 4 and 5; the head's 98.33 % half-widths, as a difference in
differences, are 0.35 %, 0.52 % and 1.17 % at depths 1 to 3 (0.52 % at depth 3
with the lower stand-in), detecting effects of 0.47 %, 0.71 % and 1.57 % with
probability 0.80, against 0.34 %, 0.52 % and 1.16 % arm against arm; the
switch's 95 % half-width, as a difference in differences, is 0.43 % at depth 2
and 0.95 % at depth 3; the post's claim's 98.33 % half-widths are 1.16 % at
depth 3 and 1.35 % at depths 4 and 5. A depth is shown more than 2 % slower
than the reference when its estimate is below about 0.9657 (depth 1 against
2), 0.9695 (depth 2 against 3) and 0.9701 (depth 3 against 4, and depth 4
against 5).

**Cost.** 10,000 requests: 7.67 to 7.97 h before the pilot, crashes and
retries, from Phase H's rates and its 18.1 s an arm-run and 0.116 s a request
beyond decoding, the other arms' decode times from the model's ratios. An
arm-run whose file is not in the page cache loads it from disk, which adds to
its start and is not in these figures. No crash is planned for: Phase H's
3,600 requests had none.

**Load pilot.** Before the run, `D_PILOT=load-m1`, with the offsets at 0,
starts each of the ten arms once with the run's argv, warms it up and sends
the first two prompts, keeping what Phase H's load pilot keeps and nothing
from which a decode rate could be derived. A check then confirms what Phase
H's control confirmed (each server's commit, the libraries' sha256, the MTP
arms' logged `n_max`, `n_min`, `p_min` and `backend_sampling`, a baseline that
drafts nothing, peak memory at least 512 MiB under the 24,123 MiB CUDA
reports, and stock clocks), and that each server's log names its arm's file
and each MTP server creates its draft context against that file. Whether the
two baselines' texts, and the two heads' texts at depths 1 to 3, are the same
is recorded. A failed check is a fault of the harness or the files: it is
repaired and the pilot run again; the pilot changes nothing else. The run
accepts a pilot of its own commit, or of an ancestor whose tree differs from
the run's in this file alone.

**What the harness must do.**

- add a script that builds the new file from the old one as
  `analysis/diag/mtp_verify.py` did, fetching only the MTP layer's bytes at
  9bf175881f7277a5721b020e78d42b0983b07cb1, and refuses unless the header
  bytes are the same, no other tensor lies in the range, and the built file's
  sha256 is the one registered above; it links the second file and writes a
  check file beside the new one, as `fetch_quant.sh` does;
- run the ten arms in one 10 x 10 Williams square of ten blocks shuffled with
  seed 20261220, an arm whose name ends in `-mtp1207` with `-m` naming the new
  file, and every argv otherwise Phase H's for its depth, with
  `--spec-draft-n-max` 3, 4 or 5 at those depths;
- `D_RUN=m1` and `D_PILOT=load-m1` beside h1 and i1, reading the prompt file's
  sha256, the record's sha256, the hang, and the new file's path and sha256
  from this section alone, as the driver reads them from Phase H's, and
  checking both files against their sha256 before a pilot or run;
- refuse a request whose server log does not name its arm's file;
- the pilot's checks above;
- the report, its families, decision and predictions, the known negative's
  text part as defined above, and each new guard with a mutation the suite
  kills.

**Not in this phase.** The stock build; the old file at depths 4 and 5; depths
above 5; `p_min` truncation; thinking off; requests in flight; long prompts;
streaming; responses past 512 tokens; unsloth's standalone MTP files; other
quantisations; the card with its clock offsets.

### Phase M results, 2026-12-11

Run `results/m1_20261210_164550`, on main at 3a32e33, after the load pilot
`results/pilot/mload_20261210_161733` on the same commit, which the driver's
control accepted (`m_control_check.txt`). The driver started at 16:45 on
2026-12-10, the square ran from 17:08:20 to 01:13:24 the next day (29,104 s,
or 8.1 h, against the 7.67 to 7.97 h of "Cost", which leave out loading a file
from disk), and the driver wrote `RUN_COMPLETE` at 01:13:24. Report:
`analysis/m_report_m1_20261210_164550.md` (`analysis/m_report.py`, which
reproduces it byte for byte from the run's directory). The run gives verdicts.

Before the square the driver checked the old file's two splits and the new
first split against their sha256, and found the new directory's second split
to be the old one's file (`m_models_check.txt`). The card ran at stock clocks
throughout. The driver read the offsets as 100 and 800, set both to 0, read
back 0 and 0, recorded maximum clocks of 2,130 and 9,751 MHz and passed
`bench/gpu_state.sh --expect-zeroed 2130,9751`; at the end it restored +100
and +800, read them back and passed `--expect` (`offsets.txt`).

**Requests and crashes.** 10,000 of 10,000 requests counted: ten arms, ten
blocks, 100 prompts. Every request counted at its first attempt, so both retry
rounds had nothing to send, and no prompt was left out by the 32-token or
ending rule. No server crashed and nothing hung: no P, D or O crash in any
arm, and `kernel.log` holds no Xid line ("-- No entries --"). The crash rule
finds none of the eight MTP arms failing (each 0 own crashes against its
baseline's 0, p 1.0000). The 17 prompts processed in a piece of 150 to 340
tokens were answered in all 1,700 of their requests.

**The families** (ratios; 100 prompts and 10 blocks in every row; 90 %
interval for the known negative, 99 % for the positive control, 98.33 % for
the head and the post's claim, 97.50 % for the choice, whose upper end is the
registered one-sided 98.75 % bound, and 95 % for the switch):

| family | comparison | ratio | interval | verdict |
|---|---|---|---|---|
| known negative | `baseline-pr33778-mtp1207` against `baseline-pr33778` | 1.0003 | 0.9994 to 1.0012 | within 0.99 to 1.01; text holds |
| positive control | `spec-mtpe-n1-pr33778-mtp1207` | 1.2849 | 1.2663 to 1.3038 | faster; eligible |
| positive control | `spec-mtpe-n2-pr33778-mtp1207` | 1.4338 | 1.3903 to 1.4787 | faster; eligible |
| positive control | `spec-mtpe-n3-pr33778-mtp1207` | 1.4523 | 1.3899 to 1.5175 | faster; eligible |
| positive control | `spec-mtpe-n4-pr33778-mtp1207` | 1.4399 | 1.3645 to 1.5194 | faster; eligible |
| positive control | `spec-mtpe-n5-pr33778-mtp1207` | 1.3938 | 1.3088 to 1.4842 | faster; eligible |
| head | depth 1 | 0.9868 | 0.9819 to 0.9917 | slower; blocks the depth-1 move |
| head | depth 2 | 1.0348 | 1.0267 to 1.0428 | faster |
| head | depth 3 | 1.1157 | 1.1030 to 1.1286 | faster |
| choice | depth 1 against depth 3 | 0.8848 | 0.8613 to 0.9089 | more than 2 % slower |
| choice | depth 2 against depth 3 | 0.9873 | 0.9722 to 1.0026 | near |
| choice | depth 4 against depth 3 | 0.9915 | 0.9745 to 1.0088 | near |
| choice | depth 5 against depth 3 | 0.9597 | 0.9380 to 0.9819 | near |
| post's claim | depth 3 against depth 2 | 1.0129 | 0.9963 to 1.0297 | not shown either way |
| post's claim | depth 4 against depth 2 | 1.0042 | 0.9785 to 1.0306 | not shown either way |
| post's claim | depth 5 against depth 2 | 0.9721 | 0.9398 to 1.0055 | not shown either way |
| switch | the new file at depth 2 against the old file at depth 2 | 1.0348 | 1.0282 to 1.0413 | the new file not shown slower |

The known negative held: without speculation the two files' 90 % interval,
0.9994 to 1.0012, lies within 0.99 to 1.01, and none of the 100 prompts judged
on text had baselines that differed in any block. The guard took k, the known
negative's estimate, as 1.0003, which left a remainder r of 0.0001 for the
head at each depth and for the switch. With the new head, MTP's rate against
its own file's baseline was lower at depth 1 and higher at depths 2 and 3 than
with the old head, and its tokens a step moved the same way: 0.9876, 1.0385
and 1.1234 (described). The two heads gave the same text in all 3,000 pairs,
1,000 at each depth (described, not judged).

**Decision.** Every new MTP arm's lower bound is above 1.01, so all five
depths are eligible. Depth 3 has the highest estimate and is the reference;
depth 1 is shown more than 2 % slower than it and depths 2, 4 and 5 are near,
so Phase A's rule chooses depth 2, the smallest near depth, and the new file's
setting is depth 2. Neither `spec-mtpe-n2-pr33778-mtp1207` nor
`spec-mtpe-n2-pr33778` fails the crash rule, and the switch does not show the
new file slower than the old file at depth 2, so later phases use the new file
at depth 2, for one request at a time, with thinking on, on prompts below
65,536 tokens, on the #33778 build. The head at depth 1 is shown slower with
the guard on the old file's side, so requests of 65,536 tokens or more, and
phases with thinking off or requests in flight, stay at depth 1 on the old
file. Both files are kept on disk. Phase I's registration is to be revised,
before any Phase I data and in a commit of its own, to run on the new file;
the setting is depth 2, so Phase I's depth-2 arm stays at depth 2. Phases J
and K use the new file. The decision was measured with the card at stock
clocks.

**Predictions.**

| prediction | result |
|---|---|
| 1. known negative within 0.99 to 1.01, and no judged prompt's baselines differing in text | hit: 1.0003, 0.9994 to 1.0012; 0 prompts differing in text |
| 2. every new MTP arm at depths 1 to 3 faster than the new baseline and eligible | hit |
| 2. the old arms at depths 1 and 2 round to 1.30 and 1.39 over the old baseline | hit: 1.30, 1.39 |
| 3. ratios to the new baseline: depth 1 1.29, depth 2 1.41 to 1.49, depth 3 1.44 to 1.55 | miss: depth 1 1.28, depth 2 1.43, depth 3 1.45 |
| 4. the head rounds to 0.99 to 1.00 at depth 1, 1.01 to 1.07 at depth 2 and 1.12 to 1.20 at depth 3, and is shown faster at depths 2 and 3 | hit: 0.99 slower, 1.03 faster, 1.12 faster |
| 4. the two heads' texts the same in every pair | hit: 0 of 3,000 pairs differ |
| 5. Phase A's rule on the new head chooses depth 2 | hit: depth 2, reference depth 3 |
| 6. the post's claim fails: depth 3 shown faster than depth 2 | miss: 1.0129, not shown either way |
| 7. unsloth's account at depth 3 fails at position 1 and holds at positions 2 and 3 | miss: -0.028, +0.105, +0.239 |
| 8. the switch does not show the new file slower | hit |

Prediction 3 missed at depth 1 alone: its ratio, 1.2849, rounds to 1.28, below
the 1.29 predicted; depths 2 and 3, at 1.43 and 1.45, were in their ranges.
Prediction 6 missed: depth 3 over depth 2 was 1.0129, and its 98.33 %
interval, 0.9963 to 1.0297, contains 1, so depth 3 was not shown faster.
Prediction 7 missed at position 1: the share of steps accepting it fell by
0.028 with the new head, within the 0.03 by which the account holds there,
where the smoke test's factors had given a fall of 0.077; at positions 2 and 3
it rose by 0.105 and 0.239. unsloth's account therefore held at all three
positions, as U's factors had given. Predictions 1 and 5, marked as ones that
may fail, hit: the new baseline ran at 1.0003 of the old one's rate, not at
the smoke test's 0.9887, and depth 2 was chosen with depth 3 the reference.

**Described, not judged.** Acceptance by draft position, the unweighted mean
of each request's `acc per pos` line: with the new head the first position was
accepted less often and the later ones more often, at every depth run with
both heads. At depth 1, 0.792 against the old head's 0.815; at depth 2, 0.780
and 0.587 against 0.804 and 0.473; at depth 3, 0.776, 0.574 and 0.432 against
0.804, 0.469 and 0.193. On the new file, tokens a step were 1.793, 2.368,
2.785, 3.085 and 3.303 at depths 1 to 5; on the old file, 1.815, 2.278 and
2.466 at depths 1 to 3. The step costs of the two heads at the same depth were
1.394 and 1.395 at depth 1, 1.644 and 1.652 at depth 2, and 1.895 and 1.918 at
depth 3. The old file's MTP arms ran at 1.3021, 1.3857 and 1.3016 of its
baseline at depths 1 to 3. The old file's three arms that Phase H ran, against
Phase H's run of each: 0.9999 for the baseline, 0.9994 at depth 1 and 0.9999
at depth 2, each 95 % interval containing 1. Over only the 49 prompts whose
every request reached 512 tokens (51 left out, so none is judged), depths 3, 4
and 5 over depth 2 were 0.9887, 0.9669 and 0.9217, and the head 0.9860, 1.0297
and 1.1039 at depths 1 to 3. By kind of prompt (geometric means of per-request
ratios), on code and maths the new file's rate against no speculation rose at
every depth from 1 to 5, from 1.3819 and 1.3715 at depth 1 to 1.9254 and
1.8574 at depth 5; on brainstorming, creative writing and general questions it
was highest at depth 2, 1.2562, 1.2619 and 1.2657, and fell to 1.0978, 1.0936
and 1.1066 at depth 5. In decode windows the card ran at a mean SM clock of
1,919 to 1,922 MHz in every arm, at 352 and 353 W without speculation and at
358 to 395 W with it.

## Phase J: the old file at depth 1 against the new file at long context

Registered 2026-12-12, after Phase M's results and Phase I's run, and before
any Phase J data: no Phase J run, smoke test or pilot had taken place when
this was first committed, and nothing in this repository records the #33778
build or the new file serving a context of more than 16,384 tokens. An earlier
draft of this phase, written for the old file alone and never merged, is
replaced by this text; its window, its memory fallback and its pilot are kept.
The harness is written after this text; what it must do is listed under "What
the harness must do" and is set out in full in `bench/J_HARNESS.md` before any
of it is written. Every planning figure below is printed by
`analysis/j2_predictions.py`, whose output is
`analysis/j2_predictions_output.md`, and `python3 analysis/j2_predictions.py
--section` prints this section whole. Any later revision is listed at the end
of this section with what had run by then.

**Why.** Requests of 65,536 tokens or more run MTP at depth 1 on the old file.
Phase G chose depth 1 on the stock build: depth 1 over depth 2 was 0.9494 at
65,536 tokens and 0.9608 at 113,664, and at 113,664 its one-sided 97.5 % upper
bound, 0.9838, was not below 0.98, so depth 1 was not shown more than 2 %
slower at both levels; depth 2's margin over depth 1 fell from 1.0650 at 1,024
tokens to 1.0408 at 113,664. Phase M then kept these requests on the old file
at depth 1 because the new head, on short prompts, was slower at depth 1
(0.9868), while it was faster at depth 2 (1.0348) and depth 3 (1.1157). Phase
M did not ask whether the new file at a greater depth beats the old file at
depth 1: on short prompts the old file at depth 1 ran at 0.9081 of the new
file at depth 2. Phase I kept the new file at depth 2 below 65,536 tokens.
This phase asks that question at long context, on Phase G's eight documents.

**Questions.** On the #33778 build, one request at a time, thinking on, on
Phase G's eight documents at 65,536 tokens and at the top level the run is
held to (113,664 tokens, or 105,472 under the memory fallback below), each arm
read over the same number of generated tokens: (1) whether the old file at
depth 1 is shown more than 2 % slower than the new file at depth 2 or at depth
3 at both levels; (2) whether the new file at depth 1 is slower or faster than
the old file at depth 1 there. Question 1, with each setting's gain over no
speculation, sets what later phases run for requests of 65,536 tokens or more;
question 2 is reported with it and changes nothing.

**Build and files.** The #33778 build alone, as Phase H registered it: its
record is `docs/builds/a274a3948-pr33778.PROVENANCE.txt` (sha256
cb2791b91d8e790857fedbbc6a841d125e950688bf8b3e1f4c3537d41e9edf48), its commit
5ad48a0798b5a832a1b480b0031ab4efa3784f65 and its tree
7e0431bce466f98658f06a81b64d7fea40fdebcf, which the driver checks with the
clone's status, the libraries' sha256 and the binary's version line, as for
Phase H; every arm-run's server log must name commit 5ad48a079. The two files
are Phase M's ("The two files"): `spec-mtpe-n1-pr33778` loads the old file,
`models/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf`, sha256
`513d029c8c267ee07c9d6742dd9958629bb73d4046604524ce3a6734b813120c`,
20,516,282,464 bytes, and every other arm the new file,
`models/UD-IQ4_XS-mtp1207/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf`, sha256
`9ac1d6d207656af457571f7acd06896f0af1a71c40cd14ea1c99d2c1d2bd1832`,
20,516,282,464 bytes, each by `-m`, and both load the second file,
`models/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf`, sha256
`419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4`,
11,520,258,240 bytes, which the new file's directory holds as a hard link to
the old one's. The two files are the same outside the MTP layer, which a
server without MTP does not evaluate; in Phase M their baselines ran at 1.0003
of each other (90 %: 0.9994 to 1.0012) with the same text at every prompt, so
one baseline, on the new file, serves every arm. The stock build is not run.

**Arms.** Six, in one 6 x 6 Williams square, six blocks, row order shuffled
with seed 20261223, which no earlier phase or draft uses:
`baseline-pr33778-mtp1207`, `spec-mtpe-n1-pr33778`,
`spec-mtpe-n1-pr33778-mtp1207`, `spec-mtpe-n2-pr33778-mtp1207`,
`spec-mtpe-n3-pr33778-mtp1207` and `spec-mtpe-n2-pr33778-mtp1207-nostream`.
The first five are streamed; `spec-mtpe-n2-pr33778-mtp1207-nostream` is the
new file's depth-2 server again with requests not streamed (the known
negative, below). The server is Phase G's as it ran
(`results/g1_20261208_110258`): Phase A's argv with a context of 114,688
tokens (`-c 114688`, or the memory fallback below) and f16 K/V for the target
and the draft, Phase E's flags, one slot, no `-ub` or `-b`, on the #33778
build's binary. Each MTP arm's argv is that of Phase G's arm at its depth, at
depth 3 Phase G's depth-2 argv with `--spec-draft-n-max` 3, and `-m` naming
its file; the two depth-2 arms have the same argv. Driver `bench/run_d.sh`
with `D_RUN=j1`; report `analysis/j_report.py`.

Why these six. The decision compares the old file at depth 1, the setting now,
with the new file at depths 2 and 3, Phase M's setting and its fastest depth
on short prompts. The baseline gives the positive control, eligibility and the
crash rule's reference. The known negative tests what streaming costs, since
every other comparison sets streamed arms against each other. The new file at
depth 1 asks whether Phase M's finding at depth 1 holds at long context. The
runner's square has one block for each arm, two for each when the number of
arms is odd, and refuses a truncated square: the five arms without the new
file at depth 1 would take ten blocks (6.78 h), the six take six (4.89 h), and
four without the known negative and the new file at depth 1 four blocks
(2.17 h) or eight (4.33 h), without a check of streaming. The document term
carries almost all of each comparison's error, so blocks beyond the square's
buy little ("Size and precision").

**Stock clocks.** Both clock offsets at 0 for the load pilot and the run, as
in Phases G, H, M and I, set, read back, checked and restored as Phase G's
"Clock state" says.

**Prompts.** The 16 prompts at 65,536 and 113,664 tokens of Phase G's run,
from `bench/g_prompts_manifest_114688.json`, sha256
`b1981537e38a28e5c5e7bad220ca62019a6a6f49ee77b31db901f4026c2f0e34`. Their
prompt files are not committed; the driver's preflight compares them with the
manifest (`python3 bench/g_prompts.py check --offline --ctx 114688`), as for
Phase G. They hold 65,410 to 65,534 and 112,916 to 113,659 tokens with
thinking on. Each arm-run sends them in Phase G's order with the requests at
1,024 and 16,384 left out: documents b1 c1 b2 c2 b3 c3 b4 c4, and within each
genre two documents start at 65,536 and two at the top level.

**Requests.** Phase G's: temperature 0, seed 42, `max_tokens` 512, no
`logprobs`, `cache_prompt` false, thinking at the template's default (effort
"high"), one at a time after Phase A's warm-up. The five streamed arms add
`"stream": true`, `"stream_options": {"include_usage": true}` and
`"timings_per_token": true`, as in Phase I; the non-streamed arm sends Phase
G's body unchanged. A streamed response's chunks are read as Phase I's "What a
streamed response carries" describes them, with its revision of 2026-12-09.
The server sends a streamed request's status line and headers when the slot
starts on the prompt, before processing it (`tools/server/server-context.cpp`
4302-4309 and 5452-5453 at 5ad48a079), and a 30 s ping can come while the
prompt is processed: in Phase G's run a prompt at 113,664 took up to 35.4 s.
Neither the headers nor a ping is an answer.

**How many tokens a response gives.** Phase G's committed lengths at these two
levels: every code response ran to the 512-token cap, and every book response
stopped before it, at 75 to 385 tokens, each arm at a length of its own, the
same in all six blocks. Phase G's reading over the cells in which every
response reached 512 tokens kept four documents at each level, fewer than the
six it needs, and judged nothing; Phase I's reading of tokens 1,025 to 2,048
was judged at no depth, because few responses ran that long. This design
therefore asks no question of a length the responses may not reach. Each cell
is read over the length every response to it reaches (the window, below): on
Phase G's lengths, 2,928 tokens an arm-run at 65,536 and 3,080 at 113,664, the
book cells 75 to 365 tokens each. The cap stays at 512: the longest prompt
leaves 1,029 cells of the context, so a cap of 1,024 would fit, but it would
lengthen only the code responses, by an amount no run has measured at long
context, and would leave the requests no longer Phase G's, on whose lengths
and times this plan rests.

**The window.** For document p and level L, k(p, L) is the fewest tokens
generated by any counted request of the five streamed arms for p at L, over
the six blocks. Each streamed request is read over its first k(p, L) tokens,
the window's end placed as Phase I places window 1's, with k(p, L) in place of
512: the last chunk that carries `timings` with the same `predicted_ms` as the
first one whose `predicted_n` reaches k(p, L), the end of the step that
generated token k(p, L) as far as the stream shows it, and the rate there is
`predicted_n / predicted_ms`. A response of k(p, L) tokens is read whole. The
same k(p, L) holds for every streamed arm and block, so each is read over the
same number of tokens of its own response; the texts may differ, since
speculation does not preserve the output. k is set by this run's lengths,
which speculation changes, but it cuts every response to a prompt at one point
and leaves no prompt out. On Phase G's lengths k would be 512 at every code
cell and 75 to 365 at the book cells, and the window would leave out 1.6 % of
a response's tokens on average and 22.0 % at most; with a request's time taken
as even along it, the window moves each of Phase G's comparisons by at most
0.01 %. How the rate runs along a response at long context has not been
measured, and a window's end can fall up to the depth past token k. A
sensitivity reading below ends every window 16 tokens earlier.

Why the window. `ignore_eos` would run every response to 512 tokens, about
half of a book response's tokens after its natural end, text no client
receives, and would change every request from Phase G's. A cap at a k taken
from Phase G's lengths needs no streaming, but a response that stops before
its k cannot be cut afterwards. Streaming leaves Phase G's prompts and request
parameters as they were and gives the whole response and any k from one
request; its cost is the known negative's arm.

**Rules.** Phase G's "Rules" apply, with its per-request reading of Phase D's
"What counts" and "Stopped runs", its checks of the prompt tokens against the
manifest, of `n_ubatch`, `n_ctx_seq`, `K (f16)`, `Drafts may degrade` and the
batch starts, its 32-token and ending rule by (document, level) cell, its
resume, retry rounds, crash classes P, D and O and its crash rule, each MTP
arm (`spec-mtpe-n1-pr33778`, `spec-mtpe-n1-pr33778-mtp1207`,
`spec-mtpe-n2-pr33778-mtp1207`, `spec-mtpe-n3-pr33778-mtp1207` and
`spec-mtpe-n2-pr33778-mtp1207-nostream`) tested against
`baseline-pr33778-mtp1207`, with these changes:

- A request's server must name the #33778 build's commit and have its
  libraries, as in Phase H, and name its arm's file as the model it loads; an
  MTP server must create its draft context against that file, as in Phase M.
- A request unanswered within its level's limit while its server lives is a
  hang: 180 s at 65,536 and 300 s at 113,664. These are Phase G's limits at
  the two levels, 7.7 and 7.6 times the slowest request of its run there; at
  105,472 the limit of 113,664 holds. A streamed request is answered when
  `data: [DONE]` arrives, and its limit runs from the sending of the request.
  On a hang the run stops without verdicts and is run once more, as Phase G's
  "Hang" says.
- A streamed request counts only if it was read to its end and its chunks meet
  Phase I's "Rules"; a stream that breaks, or ends with an error event or a
  status other than 200, is handled as Phase I says, with its revision of
  2026-12-09.
- A comparison at a level needs, for each document kept, four of the six
  blocks in which every request it uses counted; a level with more than two of
  the eight documents left out or short of blocks is not judged for that
  comparison. The known negative needs four blocks in which both depth-2 arms
  counted at every cell kept.

No verdict is computed from a run without `RUN_COMPLETE`, a pilot, a manifest
of the square or a retry that differs from the registered one, a prompts'
manifest or prompt file whose sha256 differs from the registered one, a build
whose tree or libraries differ from its record, or a model file whose sha256
differs from Phase M's, or a server log or draft context that names another
file than its arm's; and none but the known negative's when the known negative
fails or is not judged.

**Analysis.** Rate: `predicted_n / predicted_ms`, at the window's end (the
primary reading) or from a request's final `timings` (whole responses). Each
comparison is Phase G's estimator at one level: the log ratio of two arms'
requests for a document in one block, averaged over the blocks in which both
counted and then over documents, with Phase A's document and block terms and
Welch-Satterthwaite degrees of freedom. Families, Bonferroni within each, none
across them:

- **Known negative:** `spec-mtpe-n2-pr33778-mtp1207` against
  `spec-mtpe-n2-pr33778-mtp1207-nostream`, whole responses, per block over the
  16 (document, level) cells, as Phase A's noise floor: the 90 % interval must
  lie within 0.99 to 1.01. It shows that streaming and its reader cost the new
  file's depth-2 arm less than 1 % of its rate, and that the block term holds;
  a cost that rises with the tokens sent a second could be larger at depth 3,
  and a cost confined to part of a response it cannot see. If it fails or is
  not judged, the run gives no other verdict.
- **Positive control and eligibility:** `spec-mtpe-n1-pr33778`,
  `spec-mtpe-n2-pr33778-mtp1207` and `spec-mtpe-n3-pr33778-mtp1207`, the three
  settings a decision may give, against `baseline-pr33778-mtp1207` at each
  level, over the window, 99.17 % (Bonferroni over the six). An arm is faster
  at a level when the interval lies above 1; it is eligible when its lower
  bound is above 1.01 at both levels.
- **Question 1, the choice:** `spec-mtpe-n1-pr33778` against
  `spec-mtpe-n2-pr33778-mtp1207` and against `spec-mtpe-n3-pr33778-mtp1207` at
  each level, over the window. The old file at depth 1 is shown more than 2 %
  slower than a candidate at a level when the one-sided 97.5 % upper bound of
  that ratio (the upper end of the two-sided 95 % interval) lies below 0.98:
  Phase A's one-sided 95 %, Bonferroni over the two candidates within a level.
  A candidate passes when the old file at depth 1 is shown so against it at
  both levels. If none passes, the old file at depth 1 stays. If both pass,
  the choice is made in Phase A's form on point estimates: each is taken at
  its smaller estimate over the two levels (the candidate over the old file at
  depth 1), the reference is the one with the higher, and the choice is the
  smaller depth whose estimate is at least 0.98 of the reference's. This
  choice between two candidates that pass is not tested, and the README says
  so.
- **Question 2, the new head at depth 1:** `spec-mtpe-n1-pr33778-mtp1207`
  against `spec-mtpe-n1-pr33778` at each level, over the window, 97.5 %
  (Bonferroni over the two levels): faster, slower, or not shown either way.
  It is read arm against arm; the two files' baselines are not both run here,
  and Phase M's known negative bounds an offset between them.

Why the rule is so. Leaving the old file at depth 1 is the union, over the two
candidates, of an intersection over the two levels. When the old file at depth
1 is truly within 2 % of a candidate at one level or both, that candidate
passes with probability at most 2.5 %, the level at that level, whatever the
other shows, so the intersection needs no correction across the levels, and
the setting is left wrongly with probability at most 5 %, the sum over the
two, which is why the correction is made within a level. This is Phase I's
two-set rule with levels for sets, and Phase G's need of both levels, with the
setting now on the old file and its candidates on the new. Phase G took
one-sided 97.5 % for the two levels themselves; that correction is not needed
for an intersection, and it is spent here on the two candidates instead.
Between two that pass, the smaller of a candidate's two estimates takes it at
the level less favourable to it, and Phase A's form keeps the smaller depth
unless the larger is more than 2 % faster, since no test separates them.

**Decision.** For later phases with one request at a time whose requests reach
65,536 tokens or more. No decision is taken if no verdicts are computed, if
the known negative fails or is not judged, or if none of the three settings is
shown faster than no speculation at either level (the positive control; a
comparison not judged is not shown faster); then the old file at depth 1
stays, unless `spec-mtpe-n1-pr33778` fails the crash rule, and then these
requests run without speculation until a registered rerun. Otherwise, with D
the arm question 1 chooses, or the old file at depth 1 when none passes: D if
it is eligible, otherwise the other candidate if it passed question 1 and is
eligible, otherwise the old file at depth 1 if it is eligible, otherwise the
new file at the smaller eligible depth, otherwise no speculation. An arm that
fails the crash rule neither passes nor is eligible, and its comparisons are
not judged; with the old file at depth 1 failing it, question 1 has nothing to
compare and no candidate passes; a failure of `spec-mtpe-n2-pr33778-mtp1207`
or `spec-mtpe-n2-pr33778-mtp1207-nostream` leaves the known negative not
judged, and no decision is taken. A comparison the rule needs that is not
judged for another reason, its level short of documents, is read as unknown,
as in Phase G: a decision is taken when every outcome the unknown comparisons
could have gives the same setting; otherwise none is taken and the old file at
depth 1 stays, unless it fails the crash rule, when these requests run without
speculation until a registered rerun, and the README says that the setting was
not measured at the level not judged. Two candidates that both pass with an
estimate not judged leave either one possible. `setting` in
`analysis/j2_predictions.py` applies this rule.

What follows. If the setting moves to the new file, every setting with
thinking on and one request at a time runs on the new file; the old file is
still kept on disk for thinking off and requests in flight, which keep the old
file at depth 1 as Phase M decided. If the old file at depth 1 stays, nothing
changes, and the README says that the new file was not shown more than 2 %
faster at both levels at depth 2 or 3, or why the run gave no decision. If the
setting is no speculation, the README says that MTP was not shown more than
1 % faster on prompts of this length on this host, or names the arm that
failed the crash rule. The README states which case it was, with the P crashes
per attempt of the setting and of no speculation, that the setting was
measured at stock clocks with the top level the run was held to and responses
of up to 512 tokens, that it rests on the decode rate alone, and that Phase G
found MTP, counting the prompt's time, took longer per generated token than no
speculation at 65,536 and 113,664 tokens. In Phase G MTP's prompt took about
as long at depth 1 as at depth 2, 34,567 and 34,535 ms at 113,664 against
31,472 without speculation, and the two files' MTP layers have the same
tensors' shapes, so the prompt's time is not expected to order the settings;
the report describes it. Question 2 changes nothing; the README reports it
beside the decision. If it shows the new file at depth 1 faster than the old
at both levels, nothing moves on this run, and whether the depth-1 settings
move to the new file is left to a phase registered for it. If the known
negative fails, no decision is taken, and the next step is a registered
revision that reads the arms without streaming, over whole responses, Phase
G's estimand, before anything else changes, except as above when the old file
at depth 1 fails the crash rule.

**Sensitivity readings,** each reported beside the families; no decision rests
on them, and the report says which verdict any of them reverses: every family
over whole responses, Phase G's estimand; the positive control and questions 1
and 2 over windows that end at k(p, L) - 16, a cell whose k(p, L) - 16 is
below 32 left out of that reading; and Phase G's other three, without the
cells holding a repetition loop, without the terms that use a request sent
within 60 s of its server becoming ready (instance 1 of each arm-run in the
square excepted), and without the terms that use a request answered in a retry
round.

**Described, not judged:** k(p, L) and the arm that set it, against the k
Phase G's lengths give; the cells whose k is below 0.75 of the median length
of their responses; window ends placed more than the depth past token k, and
tokens without a chunk of their own; the new file at depth 1 against no
speculation; Phase A's rule among the new file's depths 1 to 3; whether the
texts of the two depth-1 arms, and of the two depth-2 arms, are the same; the
baseline and the old file at depth 1 against Phase G's runs of them (another
build and session, both at stock clocks); acceptance by draft position and
tokens a step by level; prompt processing time by arm and level; clocks and
power in decode windows; crashes by arm and class; every Xid line.

**Predictions.** From `analysis/j2_predictions.py`, a derivation and not
evidence; the numbered list below is printed there word for word. Each arm is
read on its Phase G counterpart's requests over the window (no speculation on
Phase G's baseline, depth 1 on its depth 1, depths 2 and 3 on its depth 2),
each request's rate moved by what a scenario keeps, under five scenarios: (a)
Phase G's ratios on these documents, each depth's times Phase H's #33778
effect at that depth and, on the new file, Phase M's head effect at that
depth; (b) as a, with the new head's effect gone at long context; (c) as b,
with #33778's effects gone too: Phase G's ratios as measured on the stock
build; (d) each arm's gain over its file's baseline on Phase M's short
prompts, changed from 1,024 tokens to the level as Phase G's arm of the same
depth changed; (e) as d, with the new head's change gone. Scenarios a to c
rest on Phase G's own measurements of these documents at these levels; d and e
on Phase M's prompts, another set. Depth 3, which Phase G did not run, is
depth 2 on the same build and file times Phase M's depth 3 over depth 2 on
that file, with Phase G's change of the gain from 1,024 tokens carried on from
depths 1 and 2 to depth 3 linearly in logs; so #33778's effect at depth 3,
which no run has measured, is taken as depth 2's. The change with the level,
measured on the stock build and the old file, is assumed the same on the
#33778 build and either file. How likely an outcome is takes each estimate as
normal about the scenario's ratio with only this run's and Phase G's block and
residual terms, since this run reruns Phase G's documents, the two levels
independent and a cell-by-session term taken as 0; the output also gives the
probabilities with the documents drawn anew and with an assumed
cell-by-session term.

1. The known negative holds: its 90 % interval lies within 0.99 to 1.01.
2. The old file at depth 1 and the new file at depths 2 and 3 are each faster
   than no speculation at both levels, and each is eligible.
3. Point estimates over the window, rounded to two decimals, over the five
   scenarios: over no speculation, the old file at depth 1 1.30 to 1.32 and
   1.29 to 1.31; the new file at depth 1 1.28 to 1.32 and 1.27 to 1.31; the
   new file at depth 2 1.36 to 1.45 and 1.34 to 1.43; the new file at depth 3
   1.27 to 1.46 and 1.23 to 1.41 at 65,536 and 113,664; the old file at depth
   1 over the new at depth 2 0.90 to 0.95 and 0.91 to 0.96, and over the new
   at depth 3 0.90 to 1.02 and 0.92 to 1.05; the new file at depth 1 over the
   old 0.99 to 1.00 and 0.99 to 1.00.
4. The old file at depth 1 is shown more than 2 % slower than the new file at
   depth 2 at both levels, and the rule gives the new file at depth 2 for
   requests of 65,536 tokens or more (scored on the setting). The model gives
   depth 2 a pass with probability above 0.999 in a, above 0.999 in b, 0.097
   in c, above 0.999 in d, 0.064 in e, and the rule depth 2 with probability
   above 0.999 in a, above 0.999 in b, 0.097 in c, above 0.999 in d, 0.064 in
   e (by simulation, 1.000, 0.855, 0.299, 0.998, 0.271 with the documents
   drawn anew); whether depth 3 passes is not predicted (probability above
   0.999 in a, below 0.001 in b, below 0.001 in c, 0.760 in d, below 0.001 in
   e).
5. The new file at depth 1 over the old rounds to 0.99 to 1.00 at each level;
   whether it is shown slower is not predicted: in scenario a its distance
   from 1 lies within question 2's half-width.

On these eight documents (scenarios a to c), prediction 4 turns on whether
both the new head's gain and #33778's gain at depth 2 vanish at long context.
With either kept the old file at depth 1 over the new at depth 2 is 0.9352 and
0.9467 or below (scenario b), and depth 2 passes with probability above 0.999
(0.855 with the documents drawn anew); with both gone (c) it is 0.9493 and
0.9609, Phase G's own choice, and depth 2 passes with probability 0.097
(0.299); at 113,664 it is shown with probability 0.80 only when the true ratio
is 0.9546 or below. On Phase M's prompts (e) removing the new head alone,
#33778's effect kept, gives 0.9501 and 0.9616, and depth 2 passes with
probability 0.064. In a both candidates pass; depth 2's smaller estimate over
the old file at depth 1, 1.0931, is the higher, so it is the reference and,
the smaller depth, the rule's choice; depth 3's, 1.0820, is 0.9899 of it, and
depth 3 would be chosen only above 1.0931 / 0.98 = 1.1154. Depth 3's change
with the level is extrapolated, not measured: Phase G's depth 2 lost more of
its gain than depth 1 from 1,024 tokens to 113,664, and the model carries that
on to depth 3.

A prediction is not scored when a comparison it uses is not judged or gives no
verdict, or when it involves an arm that fails the crash rule, with one
exception: in a run without verdicts prediction 1 alone is scored, on the
known negative's interval, when the known negative was judged and the run's
prompts, build and files are the registered ones. If the run is held to
105,472 tokens, predictions 3 and 5 are scored at 65,536 alone, and prediction
4 on the setting the rule gives at the two levels the run has.

**Size and precision.** Phase G's terms by document and block stand for this
run's: depth 1 against depth 2 for the old file at depth 1 against the new at
depth 2, and the same with every term multiplied by 2.762, the ratio of Phase
M's planning variances on short prompts, against the new at depth 3. With six
blocks the old file at depth 1 is shown more than 2 % slower than the new file
at depth 2 when its estimate is below about 0.9589 at 65,536 and 0.9571 at
113,664, and than the new file at depth 3 below 0.9452 and 0.9422. The
positive control's 99.17 % half-widths are 2.50 % and 3.60 % for the old file
at depth 1; 4.37 % and 4.86 % for the new file at depth 2; 6.28 % and 6.99 %
for the new file at depth 3, and a setting is eligible when its estimates are
above about 1.0352 and 1.0464 (the old file at depth 1); 1.0541 and 1.0591
(the new file at depth 2); 1.0734 and 1.0806 (the new file at depth 3). The
known negative's 90 % half-width is 0.26 %, with twice the block and residual
terms of Phase G's depth-2 arm as its stand-in. Question 2's 97.5 % half-width
is 1.57 %, detecting 2.08 % with probability 0.80, and it shows the new file
at depth 1 slower with probability 0.34 at a level whose true ratio is Phase
M's 0.9868; its stand-in is Phase M's terms of the two heads at depth 1. The
document term carries almost all of each MTP comparison's error, so more
precision about documents like these would need more documents, not blocks;
rerunning these eight gives none.

**Cost.** From Phase G's measured times, its run's request wall times at the
two levels and 19.3 s an arm-run beyond its requests, each arm at its Phase G
counterpart's times: arm-runs of 7.8 min without speculation and 8.2 min with
it, and 576 requests in 4.89 h before the pilot, crashes and retries; the load
pilot about 13.1 min. Phase M, which alternated the two files, took 18.0 s an
arm-run beyond its requests, and Phase H, on one file, 18.1 s. No crash is
planned for: Phase G's 576 requests and Phase M's 10,000 had none, at stock
clocks.

**Load pilot.** Before the run, `D_PILOT=load-j1`, with the offsets at 0,
starts each of the six arms once with the run's argv and request bodies, warms
it up and sends b1 at 65,536, b1 at the top level, c1 at the top level (a code
document, whose response runs to the cap at the deepest context) and b1 at
65,536 again (no reuse). Phase G's rules for its load pilot apply: a request's
limit is 900 s and a request gets up to four attempts; P and O crashes do not
fail the pilot, but every arm needs an answered request at each level, and a
pilot in which an arm has none at a level is run once more, and if the rerun
ends the same way, Phase J does not run under this text; a request unanswered
within 900 s while its server lives is a hang, and a request whose four
attempts end in crashes, one of them a load failure, stops the pilot; either
is run once more after the kernel log and the card's state have been read, and
if the rerun stops the same way, Phase J does not run under this text, at
either context. The pilot keeps what Phase G's load pilot keeps, its prompt
times among them, and nothing from which a decode rate could be derived; the
runner checks each stream as it reads it and keeps counts and the checks'
outcomes, not the timings, as in Phase I. A check then confirms what Phase G's
control confirmed (prompt tokens against the manifest, no reuse, `n_ubatch`,
`n_ctx_seq`, `K (f16)`, no `Drafts may degrade` line, the batch starts, the
memory margin and stock clocks), what Phase H's confirmed of the build (each
server's commit, the libraries' sha256, the MTP arms' logged `n_max`, `n_min`,
`p_min` and `backend_sampling`, a baseline that drafts nothing), what Phase
M's confirmed of the files (each server's log names its arm's file and each
MTP server creates its draft context against it), and what Phase I's confirmed
of each streamed request, with its revision of 2026-12-09, and that a window's
end can be placed at every length from 32 tokens to the response's own.

The memory margin is the check Phase G's pilots failed twice. Phase G's last
pilot at this context peaked at 22,183 MiB without speculation and 23,401 and
23,403 MiB with MTP, against the 23,611 MiB allowed, 512 under the 24,123 MiB
CUDA reports. In Phase M's pilot the two files peaked alike at each depth, and
depth 3 at depth 2's peak, so the MTP arms are expected near 23,403 MiB, 208
under the limit. The pilot must show every arm's peak at or under the limit
and no allocation failure in any server's log.

**The memory fallback.** If the pilot at a context of 114,688 tokens fails the
margin, every arm moves to a context of 106,496 tokens with a top level of
105,472, the next step of 8,192 cells below Phase G's, and a new load pilot
follows there. Its prompts are built by `bench/g_prompts.py` with 105,472 in
place of the top level (`--ctx 106496`), offline, from the sources archived
outside the repository; the manifest `bench/g_prompts_manifest_106496.json`,
sha256 `aefc3ff1ee51dc12d5758adde1bac461d28f08d778721e45b976e069c61e0502`, was
built so before this text, the script's `check --offline` at that context
rebuilds it byte for byte, and its 24 prompts below the top level are those of
Phase G's manifest at 114,688, entry for entry. At 105,472 the prompts hold
105,287 to 105,471 tokens with thinking on; one, book-daniel-deronda's, has a
partial piece of 299 tokens, in the range of 150 to 340 named under Phase G's
"The Xid 109 hang". Phase G's three pilots fell by 250 MiB with MTP for each
8,192 cells of context; carried on, the MTP arms would peak near 23,153 MiB at
106,496, 458 under the limit. The pilot there must show what the first pilot
must, the margin among it, under the same rules. The run uses the first
context whose pilot passes, 114,688 or 106,496; if both pilots fail the
margin, Phase J does not run under this text.

**The pilot's addendum.** A dated addendum written before the run records the
pilot that passed and gives the run's context and manifest, each alone on a
line of its own in these backticked forms and no other: `J_CTX=C`, with C
114688 or 106496, and `J_MANIFEST_SHA256=H`, with H the sha256 this section
gives for that context's manifest; the two are given together. If the pilot's
longest prompt time at a level exceeds a third of its limit, that level's
limit changes by Phase G's rule under "Hang", and the addendum gives the two
levels' limits on a line of their own as `J_REQUEST_LIMITS=65536:A,T:B`, alone
on its line, T the top level in plain digits (C less 1024) and A and B whole
seconds of at least 1; otherwise it gives none, and the limits of the hang's
item hold. `D_PILOT=load-j1` runs at a context of 114,688 tokens unless an
addendum holds the line `J_FALLBACK=106496`, alone on its line, which an
addendum gives only when it records a pilot at 114,688 that failed the memory
margin and no other check; then it runs at 106,496. As the driver's guard
reads an addendum, with the form lines left out, no sentence holds "limit" and
a number of seconds ("s", "second" or "seconds") in either order, "a hang: "
or "unanswered within " followed by a number, or a context as a backticked `-c
N`. A failed check other than the margin, a hang, a load failure and a level
with no answered request is a fault of the harness, the build or a file: it is
repaired and the pilot run again, and the pilot changes nothing else. The run
accepts a pilot of its own commit, or of an ancestor whose tree differs from
the run's in this file alone.

**What the harness must do.** Written out in `bench/J_HARNESS.md`:

- run the six arms, `baseline-pr33778-mtp1207`, `spec-mtpe-n1-pr33778`,
  `spec-mtpe-n1-pr33778-mtp1207`, `spec-mtpe-n2-pr33778-mtp1207`,
  `spec-mtpe-n3-pr33778-mtp1207` and `spec-mtpe-n2-pr33778-mtp1207-nostream`,
  on the #33778 build's binary taken from its record as for Phase H, in one 6
  x 6 Williams square of six blocks shuffled with seed 20261223, with Phase
  G's argv at a context of 114,688 tokens, or of 106,496 under the fallback,
  f16 K/V, `-m` naming each arm's file, `--spec-draft-n-max` 3 at depth 3, and
  the two depth-2 arms with the same argv;
- `bench/retest_runner.py` resolving `-mtp1207` and `-nostream` together under
  Phase J's settings, `-nostream` outermost, an arm's file and its stream read
  from its name, as for Phase I;
- send the 16 prompts at 65,536 and the top level of the manifest named above
  or the fallback's, in Phase G's order with the other levels left out and
  with Phase G's tags, after checking the manifest's sha256 against this
  section and the prompt files against the manifest, and check each request as
  Phase G's runner does;
- on the streamed arms, add Phase I's three fields and read the stream with
  Phase I's reader, keeping every step's end with its counters and refusing a
  stream that breaks Phase I's "Rules" with its revision of 2026-12-09;
  `spec-mtpe-n2-pr33778-mtp1207-nostream` sends Phase G's body;
- for the hang, run each level's limit from the sending of the request to
  `data: [DONE]`; the headers, sent before the prompt is processed, and a ping
  are not an answer;
- `D_RUN=j1` and `D_PILOT=load-j1` beside g1, m1 and i1: zero and restore the
  clock offsets as for Phase G, check the build as for Phase H and the three
  model files against their sha256 and sizes as for Phase M, and read from
  this section alone, from its `## Phase J:` heading to the next `## `
  heading, its addenda included, each of these exactly once or refuse the run:
  the two manifests' forms (`` `path`, sha256 `hex` ``), the build record's
  (`` `path` (sha256 hex) ``), the hang item's "is a hang: N s at 65,536 and M
  s at 113,664.", and each model file's (`` `path`, sha256 `hex`, N bytes ``);
  and the addenda's `J_CTX`, `J_MANIFEST_SHA256`, `J_REQUEST_LIMITS` and
  `J_FALLBACK` lines, refusing an addendum whose forms disagree with each
  other or with this section, or that the guard above catches; the addendum's
  limits, when given, take precedence over the hang's item, and the runner and
  the report take the context and the top level from `J_CTX`;
- refuse a request whose server log does not name its arm's file, or whose MTP
  draft context names another, and refuse a pilot or a run unless the new
  file's directory holds the second file as the same inode as the old file's,
  the hard link the new file's arms open;
- `bench/run_d.sh`'s guard of an addendum widened to the form above: a number
  of seconds written as "s", "second" or "seconds" (`s(econds?)?\b`, where it
  now reads `s\b`);
- the pilot's checks above, kept without timings, the memory margin among
  them;
- `bench/d_argv_check.py` and `analysis/d_report.py`'s `RUNS["j1"]` for the
  six arms, the two files, the six blocks and the seed;
- the report: k(p, L) for each cell, the window rates, the families, the
  decision as `setting` in `analysis/j2_predictions.py` gives it, with
  question 1's rule as `rule` there and its defaults, the predictions as
  scored at the run's top level, the sensitivity readings and the described
  items; and each new guard with a mutation the suite kills.

**Not in this phase.** The stock build; the old file at depths 2 and 3; depths
above 3; the levels of 1,024 and 16,384 tokens; contexts above 114,688 tokens
and below 106,496; responses past 512 tokens, and `ignore_eos`; documents
other than Phase G's eight; thinking off; requests in flight; the card with
its clock offsets.

### 2026-12-13: the load pilot at 114,688 tokens

The load pilot `results/pilot/jload_20261213_045949`, on main at the merge of
Phase J's harness, passed every check at a context of 114,688 tokens, the
memory margin among them. At each level the longest prompt time was under a
third of its hang limit, so the hang item's limits hold.

`J_CTX=114688`
`J_MANIFEST_SHA256=b1981537e38a28e5c5e7bad220ca62019a6a6f49ee77b31db901f4026c2f0e34`

### Phase J results, 2026-12-13

Run `results/j1_20261213_055404`, on main at def447b, after the load pilot
`results/pilot/jload_20261213_045949` on 19a0b7f, an ancestor whose tree
differs from the run's in this file alone, which the driver's control accepted
(`j_control_check.txt`). The driver started at 05:54 on 2026-12-13, the square
ran from 06:24:53 to 11:18:42 (17,629 s, or 4.9 h, against the 4.89 h of
"Cost" before the pilot, crashes and retries), and the driver wrote
`RUN_COMPLETE` at 11:18:43. Report: `analysis/j_report_j1_20261213_055404.md`
(`analysis/j_report.py`, which reproduces it byte for byte from the run's
directory and the prompt files; in a tree without them, which are not
committed, it adds a note that it could not compare them with the manifest).
The run gives verdicts.

The load pilot ran at a context of 114,688 tokens and passed every check: the
arms peaked at 22,183 MiB without speculation and 23,401 to 23,405 MiB with
MTP, against the 23,611 MiB allowed, and none of its 24 requests crashed. Its
longest prompt took 19 s at 65,536 tokens and 35 s at 113,664 (`pp.json`).

Before the square the driver checked the old file's two splits and the new
first split against their sha256, found the new directory's second split to be
the old one's file (`m_models_check.txt`), and rebuilt the manifest's 32
prompts offline with no difference (`g_prompts_check.txt`). The card ran at
stock clocks throughout. The driver read the offsets as 100 and 800, set both
to 0, read back 0 and 0, recorded maximum clocks of 2,130 and 9,751 MHz and
passed `bench/gpu_state.sh --expect-zeroed 2130,9751`; at the end it restored
+100 and +800, read them back and passed `--expect` (`offsets.txt`).

**Requests and crashes.** 576 of 576 requests counted: six arms, six blocks,
16 prompts. Every request counted at its first attempt, so both retry rounds
had nothing to send, and no cell was left out by the 32-token or ending rule.
No server crashed and nothing hung: no P, D or O crash in any arm, and
`kernel.log` holds no Xid line ("-- No entries --"). The crash rule finds none
of the five MTP arms failing (each 0 own crashes against its baseline's 0, p
1.0). The 36 requests on b4 at 113,664, the one prompt processed in part as
150 to 340 tokens at once (248 tokens), were all answered.

**The families** (ratios over the window, but for the known negative, over
whole responses; six blocks in every row; 90 % interval for the known
negative, 99.17 % for the positive control, 95 % for question 1, whose upper
end is the registered one-sided 97.5 % bound, and 97.50 % for question 2):

| family | comparison | level | ratio | interval | verdict |
|---|---|---|---|---|---|
| known negative | the new file at depth 2, streamed against not streamed | 16 cells | 1.0000 | 0.9983 to 1.0018 | holds |
| positive control | the old file at depth 1 against no speculation | 65,536 | 1.3131 | 1.2789 to 1.3482 | faster; eligible |
| positive control | the old file at depth 1 against no speculation | 113,664 | 1.3055 | 1.2592 to 1.3536 | faster; eligible |
| positive control | the new file at depth 2 against no speculation | 65,536 | 1.4546 | 1.3939 to 1.5179 | faster; eligible |
| positive control | the new file at depth 2 against no speculation | 113,664 | 1.4549 | 1.3546 to 1.5626 | faster; eligible |
| positive control | the new file at depth 3 against no speculation | 65,536 | 1.4778 | 1.3684 to 1.5960 | faster; eligible |
| positive control | the new file at depth 3 against no speculation | 113,664 | 1.4697 | 1.3530 to 1.5964 | faster; eligible |
| question 1 | the old file at depth 1 against the new file at depth 2 | 65,536 | 0.9027 | 0.8736 to 0.9328 | the old file at depth 1 more than 2 % slower |
| question 1 | the old file at depth 1 against the new file at depth 2 | 113,664 | 0.8973 | 0.8654 to 0.9305 | the old file at depth 1 more than 2 % slower |
| question 1 | the old file at depth 1 against the new file at depth 3 | 65,536 | 0.8885 | 0.8520 to 0.9266 | the old file at depth 1 more than 2 % slower |
| question 1 | the old file at depth 1 against the new file at depth 3 | 113,664 | 0.8883 | 0.8524 to 0.9258 | the old file at depth 1 more than 2 % slower |
| question 2 | the new file at depth 1 against the old file at depth 1 | 65,536 | 1.0015 | 0.9811 to 1.0224 | not shown either way |
| question 2 | the new file at depth 1 against the old file at depth 1 | 113,664 | 0.9931 | 0.9782 to 1.0082 | not shown either way |

The known negative held: streamed against not streamed, the new file's depth-2
server ran at 1.0000, its 90 % interval, 0.9983 to 1.0018, within 0.99 to
1.01, and the two depth-2 arms gave the same text in all 96 request pairs
(described, not judged). The old file at depth 1 and the new file at depths 2
and 3 were each faster than no speculation at both levels, and each is
eligible, its lower bound above 1.01 at both.

**Question 1.** The old file at depth 1 was shown more than 2 % slower than
the new file at depth 2, at 0.9027 and 0.8973 at 65,536 and 113,664 tokens,
and than the new file at depth 3, at 0.8885 and 0.8883: the upper ends of its
intervals, 0.9328 and 0.9305 against depth 2 and 0.9266 and 0.9258 against
depth 3, each lie below 0.98. Both candidates pass. Phase A's form on point
estimates takes each at its smaller estimate over the two levels, the
candidate over the old file at depth 1: depth 3's was the higher, so it is the
reference, and depth 2's was at least 0.98 of it, so the form gives depth 2,
the smaller depth. This choice between two candidates that pass is not tested.

**Question 2.** The new file at depth 1 against the old file at depth 1 was
not shown faster or slower at either level: 1.0015 (97.50 %: 0.9811 to 1.0224)
at 65,536 and 0.9931 (0.9782 to 1.0082) at 113,664. On Phase M's short prompts
the new head at depth 1 was shown slower, at 0.9868 of the old head's rate;
the registration gave question 2 a probability of 0.34 of showing the new file
slower at a level whose true ratio is that one. Question 2 changes nothing.

**Decision.** The known negative held and each of the three settings was shown
faster than no speculation, so the rule applies, and no arm fails the crash
rule. Question 1 gives the new file at depth 2, which is eligible, so for
later phases with one request at a time whose requests reach 65,536 tokens or
more, with thinking on, the setting moves from the old file at depth 1 to the
new file at depth 2, on the #33778 build. As "What follows" registers, every
setting with thinking on and one request at a time then runs on the new file;
the old file stays on disk for thinking off and requests in flight, which keep
the old file at depth 1 as Phase M decided and which this run did not measure.
The P crashes per attempt were 0 of 96 for the new file at depth 2 and 0 of 96
without speculation. The setting was measured at stock clocks, at 65,536
tokens and at 113,664, the top level the run was held to, with responses of up
to 512 tokens; it rests on the decode rate alone, and Phase G found MTP,
counting the prompt's time, took longer per generated token than no
speculation at 65,536 and 113,664 tokens.

**Predictions.**

| prediction | result |
|---|---|
| 1. the known negative's 90 % interval within 0.99 to 1.01 | hit: 0.9983 to 1.0018 |
| 2. the old file at depth 1 and the new file at depths 2 and 3 each faster than no speculation at both levels, and each eligible | hit |
| 3. point estimates over the window, rounded to two decimals, in the ranges the five scenarios give | miss: 1.31, 1.31; 1.32, 1.30; 1.45, 1.45; 1.48, 1.47; 0.90, 0.90; 0.89, 0.89; 1.00, 0.99 |
| 4. the old file at depth 1 shown more than 2 % slower than the new file at depth 2 at both levels, and the rule giving the new file at depth 2 | hit: the new file at depth 2 |
| 5. at each level, the new file at depth 1 over the old rounding to 0.99 to 1.00 | hit: 1.00, 0.99 |

Prediction 3 missed at six of its fourteen figures: the new file at depth 2
over no speculation at 113,664 at 1.45 (1.34 to 1.43), the new file at depth 3
over no speculation at 65,536 at 1.48 (1.27 to 1.46), the new file at depth 3
over no speculation at 113,664 at 1.47 (1.23 to 1.41), the old file at depth 1
over the new at depth 2 at 113,664 at 0.90 (0.91 to 0.96), the old file at
depth 1 over the new at depth 3 at 65,536 at 0.89 (0.90 to 1.02) and the old
file at depth 1 over the new at depth 3 at 113,664 at 0.89 (0.92 to 1.05); the
other eight were in their ranges. Each miss lies on the same side: the new
file at depths 2 and 3 ran faster against no speculation, and the old file at
depth 1 slower against them, than the five scenarios gave. The scenarios take
the change of MTP's gain with the prompt's length from Phase G's run of the
old file on the stock build, and carry it on to depth 3, which Phase G did not
run. There, over whole responses, depth 2 fell from 1.3884 at 65,536 to 1.3641
at 113,664; here, over whole responses (the first sensitivity reading,
described, not judged), the new file at depth 2 fell from 1.4497 to 1.4487.
Predictions 1, 2, 4 and 5 hit.

**Sensitivity readings.** None of the five reversed a verdict: every family
over whole responses, windows that end 16 tokens earlier, and leaving out the
cells holding a repetition loop, the requests sent within 60 s of their server
becoming ready and those answered in a retry round.

**Described, not judged.** The window's k was 512 at every code cell and 75 to
365 tokens at the book cells, against Phase G's 75 to 365; it was below Phase
G's at four book cells, b1 at 113,664 (158 against 162), b2 at 113,664 (258
against 288), b3 at 65,536 (219 against 249) and b4 at 65,536 (232 against
266), and at no cell below 0.75 of the median length of its responses. No
window end was placed more than the depth past token k and every window was
placed; 2,424 tokens of the counted streamed requests had no chunk of their
own. Against no speculation the new file at depth 1 ran at 1.3151 and 1.2965
at 65,536 and 113,664, and Phase A's rule among the new file's depths 1 to 3
gave depth 2 at both levels, depth 3 having the highest estimate. The two
depth-1 arms gave the same text in all 96 request pairs. Against Phase G's
runs, on the stock build and in another session, the baseline ran at 0.9996
and 0.9985 and the old file at depth 1 at 0.9969 and 0.9936 over whole
responses. Acceptance by draft position, the mean share of steps accepting at
least that many drafted tokens, was at 65,536 and 113,664: for the old file at
depth 1, 0.836 and 0.837; for the new file at depth 1, 0.836 and 0.821; for
the new file at depth 2, positions 1 and 2, 0.795 and 0.603, and 0.802 and
0.618; for the new file at depth 3, positions 1 to 3, 0.804, 0.587 and 0.439,
and 0.795, 0.590 and 0.457. Tokens a step at the two levels were 1.824 and
1.824 for the old file at depth 1, 1.821 and 1.808 for the new file at depth
1, 2.389 and 2.380 for the new file at depth 2 and 2.770 and 2.797 for the new
file at depth 3. A prompt took 17.7 and 31.5 s on average without speculation
at 65,536 and 113,664 tokens, and 19.3 and 34.5 to 34.6 s with MTP. In decode
windows the card ran at a mean SM clock of 1,908 to 1,916 MHz in every arm, at
357 and 360 W without speculation and 364 to 385 W with MTP, the power cap
reached in 25 to 34 of the 110 to 178 samples of an arm at a level.

### Erratum to Phase J: tokens a step and 0.9081, 2026-12-15

Phase J's tokens a step are each level's tokens over its steps, pooled over
the level's requests: the sum of n - 1 over the sum of n - 1 less the accepted
tokens, over whole responses. At 65,536 and 113,664 tokens that gives the old
file at depth 1 1.824, 1.824; the new file at depth 1 1.821, 1.808; the new
file at depth 2 2.389, 2.380; the new file at depth 3 2.770, 2.797, the
figures the results above and the README give. Phase H's registration defines
tokens a step per request, (n - 1) / (n - 1 - accepted), and Phase J's did not
say which; averaged over requests that way the figures are the old file at
depth 1 1.835, 1.837; the new file at depth 1 1.839, 1.820; the new file at
depth 2 2.399, 2.425; the new file at depth 3 2.830, 2.841. Phase J's
registration and the README also give 0.9081 for the old file at depth 1
against the new file at depth 2 on Phase M's prompts: that is each arm's ratio
to its own file's baseline, divided; the two arms compared directly, prompt by
prompt and block by block, give 0.9079. No verdict changes;
`analysis/disclosures.py` prints these figures from the run.

## Phase K: the power limit, decode rate and board energy, on the new file

Registered 2026-12-13, after the results of Phases M and I and Phase J's load
pilot, and before any Phase K data: no Phase K run, smoke test or pilot had
taken place when this was first committed, and no power limit other than 420 W
had been set on this card at stock clocks in this repository. The loaded probe
below set 280 and 220 W under llama-bench, with the clock offsets as booted,
for this text. An earlier draft of this phase, written for the old file and
Phase H's arms and never merged, is replaced by this text; its instruments,
its restore and its idle probe are kept. The harness is written after this
text; what it must do is listed under "What the harness must do" and is set
out in full in `bench/K_HARNESS.md` before any of it is written. Every
planning figure below is printed by `analysis/k2_predictions.py`, whose output
is `analysis/k2_predictions_output.md`, and `python3
analysis/k2_predictions.py --section` prints this section whole. Any later
revision is listed at the end of this section with what had run by then.

**Why.** Every phase so far ran at a power limit of 420 W except L1's power
block, which lowered it to 350, 280 and 220 W under llama-bench, with the
clock offsets, two invocations at each, and found that tg128 at 220 W kept
0.853 of its rate at 420 W. In Phase M's decode windows the new file drew
352.1 W without speculation and 358.7, 371.2 and 380.4 W at depths 1, 2 and 3,
under 420 W, and the power-cap reason was set in 3.9 to 5.3 % of the samples
in them; in Phase I's decode windows, with streamed responses of up to 2,048
tokens, the same four arms drew 352 W, 359 W, 373 W and 384 W. MTP's gain in
rate comes with more power, and the energy per token is the power over the
rate, so a cap could change both MTP's gain and which depth costs the least
energy. Over Phase M's arm-runs, on the 1 s trace, depths 1, 2 and 3 took
0.8129, 0.7706 and 0.7930 of no speculation's energy per generated token at
420 W. Nothing in this repository has measured energy at a lower limit.

**Questions.** On the #33778 build and the new file, one request at a time,
thinking on, not streamed, at stock clocks, on Phase H's 100 prompts with
responses of up to 512 tokens, at board power limits of 420, 350, 280, 250 and
220 W:

1. At each limit, the decode rate and the board energy per generated token of
   depths 1, 2 and 3 against no speculation and against each other.
2. At each limit, which depth is best on energy per token and which on rate,
   each by Phase A's rule.
3. How each arm's rate and energy per token change with the limit against its
   own at 420 W; the highest limit at which its rate is shown lower than at
   420 W; and the limit of least energy per token by Phase A's rule over the
   limits.

None of the answers changes a setting of later phases (Decision); what follows
each outcome is stated there.

**Arms and limits.** Four arms, all on the new file: no speculation and depths
1, 2 and 3. Phase M ran exactly these four on this file and gives every
planning figure below; depth 2 is later phases' setting (Phases M and I),
depth 3 Phase M's fastest depth on short prompts, and depth 1 the smallest;
four arms make one 4 x 4 Williams square at each limit. The old file is not in
this phase. Its remaining settings, thinking off and requests in flight, are
not what this phase measures, and the harness does not need its first file,
which may be deleted later and fetched again. The limits: 420 W, this card's
setting in every phase; 350, 280 and 220 W, the limits L1 ran below it; and
250 W, between L1's 280 and 220 W. 220 W is the lowest L1 ran, and nothing
below it is run. The loaded probe read the card's range from NVML as 100 to
450 W, with a default of 420 W.

**What is measured, and what is not.** The board's energy only. This phase
reads nothing but the card: the CPU, the memory and the rest of the host are
not measured, and the model's n-gram table (`per_layer_token_embd`), read on
the CPU for every token, costs energy this phase does not see. The board's
power is read two ways, through NVML in a sampler the driver starts; Phase M's
1 s `nvidia-smi` trace and 5 s host sampler run as before, and neither reads
the counter:

- the energy counter (`nvmlDeviceGetTotalEnergyConsumption`, millijoules since
  the driver loaded), read only at the two ends of a window;
- field 186 (`NVML_FI_DEV_POWER_INSTANT`), read every 0.1 s, and its trapezoid
  integral over the same window.

`nvml.h` of the CUDA 13.3 toolkit says that on Ampere (except GA100)
`nvmlDeviceGetPowerUsage`, which is `power.draw`, returns power averaged over
1 s; it gives an accuracy for that reading, within 5 % of the draw, only for
Fermi and Kepler, and none for the counter. The earlier draft's probe tested
the counter on the idle card only
(`analysis/diag/nvml_energy_reads_output.txt`). So this text rests on a probe
under load, `analysis/diag/nvml_energy_reads_loaded/`
(`analysis/diag/nvml_energy_reads.py --loaded`, commit 442a3c6): the #33778
build's llama-bench decoding on the new file, at 420, 280 and 220 W with the
clock offsets as booted (not this phase's stock clocks), 72 windows of 1, 10,
60 and 300 s, each reading both ways and `nvmlDeviceGetPowerUsage` every
0.25 s. The counter over the field-186 integral, the largest distance of the
log ratio from 0 over the three caps: 7.58 % over 1 s windows, 0.81 % over
10 s, 0.15 % over 60 s and 0.07 % over 300 s. In the 60 s windows without
field-186 reads the counter over the 1 s power was 99.93 % (median), as in
those that read it (99.93 %): reading field 186 ten times a second did not
move the counter.

Field 186 is not read as fresh ten times a second. In the probe 26,236 of
32,796 consecutive reads repeated the one before, and 6,538 of the 6,559
intervals between changes of its value lay within 0.05 s of 0.5 s: on this
card and driver it changes every 0.5 s. NVML's timestamp of a read lay 0.4 to
1.1 ms before the middle of the call, the time of the query, not of the
measurement, so the sampler records each read's own time and which reads
changed the value. The 1 s windows' largest distance, 7.58 %, is one window,
the probe's last (220 W), in which the counter's rise was 107.88 % of the
field-186 integral and 107.93 % of the 1 s power, two readings that agreed
with each other; its cause is not known. Without it the largest distance over
1 s is 2.62 %, the SD 0.78 % and the median -1.18 %, and moving field 186 by
0.2 s either way changes those windows by at most 0.30 %.

Three choices follow. Windows last minutes: one window is an arm-run of 100
requests, 4.09 to 5.51 min at 420 W in Phase M, longer under a cap; a request
lasts seconds, where the two readings parted by up to 0.81 % and 7.58 %, so a
request's energy is described only. The two readings are registered side by
side, with a tolerance fixed from the probe: twice the largest distance over
its windows of 60 s or more (0.152 %), rounded up to 0.1 %, that is 0.4 %.
Whether that holds for this phase's load, at stock clocks, at 350 and 250 W,
which the probe did not run, and with the gaps between requests, is first
tested in the run (prediction 3); what follows when it does not is under
Decision. And the verdicts are on ratios between arms at the same limit, or of
an arm with itself across limits: no external meter is used and NVML gives no
accuracy for this card, and a ratio cancels an error proportional to the power
that does not vary with the load or the limit. An across-limit ratio rests on
that last condition, which nothing here tests.

Reading the counter loses energy. On the idle card one read lost at most
1.96 J, or 60.6 ms of the card's power; two reads a window cost the window
with the least energy here (62.1 kJ) 0.006 % of it, or the shortest window
(`spec-mtpe-n3-pr33778-mtp1207` at 420 W) 0.049 %, both under the tolerance.

**Metrics.**

- Rate: `predicted_n / predicted_ms` per request, as in Phase A.
- Energy per token, a window: an arm-run's energy over the tokens its requests
  generated (the sum of their `predicted_n`), read two ways, the counter's
  rise between its two reads and the field-186 integral over the same span.
  The first read is taken before the arm-run's first request after its
  warm-up, the second after its last response and before its server is
  stopped; each is beside a field-186 sample and timed, as a sample is, at the
  midpoint of the clock readings around the call; the span holds prefill,
  decoding, the client's gaps and the card's power between requests, and not
  the server's start, warm-up or teardown.
- The window's ends: the runner and the sampler share CLOCK_MONOTONIC. The
  runner records each request's send and the receipt of its response on it,
  and the sampler the clock before and after each read of the counter. A
  window has an energy figure only if the first read ended before the first
  request was sent, and the second began after the last response came and
  before the server was told to stop. Each read is a mark the runner sends and
  waits for the sampler to confirm, the second before the server is stopped; a
  mark not confirmed in time leaves the arm-run without an energy figure and
  keeps its rates.
- A window also has a figure only when its arm-run ran without a crash, every
  request counted at its first attempt, and the field-186 reads run across it
  with no gap above 0.25 s.
- Agreement: a window counts for energy when |log(counter / integral)| is at
  most 0.4 %; a window outside it gives no energy figure, its rates still
  count, and the report gives its readings.
- Described only: each request's decode-window energy, the integral of field
  186 over the `predicted_ms` before its response's end, placed on the wall
  clock as Phase M's report placed it on the 1 s trace, over its
  `predicted_n`, and the same with the window's ends moved one update of field
  186, 0.5 s, either way; and the floor, the mean of field 186 over 30 s with
  no server and the card at P8, before the warm-up arm-run and after the last
  block, with every energy figure less the floor times its span beside it.
  Phase M's trace gives 32.0 W before its first server. The floor is the bare
  card's, not its power between requests, so a figure less the floor is not
  the energy a request adds.

**Heat.** Each window's record holds the clock event reasons read once a
second, among them software thermal slowdown (0x20), hardware thermal slowdown
(0x40) and the hardware power brake (0x80), with the temperature and the fan's
speed, and the report gives them by arm and limit. Thermal slowdown is part of
the condition at a limit: a window that had it is reported, not left out. In
Phase M's decode windows at 420 W, blocks 1 to 9, 50 of 9,391 samples had
software thermal slowdown, none hardware slowdown or the power brake, and the
card reached 84 C.

**Build and file.** The #33778 build alone, as Phase H registered it: its
record is `docs/builds/a274a3948-pr33778.PROVENANCE.txt` (sha256
cb2791b91d8e790857fedbbc6a841d125e950688bf8b3e1f4c3537d41e9edf48), its commit
5ad48a0798b5a832a1b480b0031ab4efa3784f65 and its tree
7e0431bce466f98658f06a81b64d7fea40fdebcf, which the driver checks with the
clone's status, the libraries' sha256 and the binary's version line, as for
Phase H; every arm-run's server log must name commit 5ad48a079. Every arm
loads the new file of Phase M ("The two files"),
`models/UD-IQ4_XS-mtp1207/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf`, sha256
`9ac1d6d207656af457571f7acd06896f0af1a71c40cd14ea1c99d2c1d2bd1832`,
20,516,282,464 bytes, by `-m`, with its second file in the same directory,
`models/UD-IQ4_XS-mtp1207/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf`, sha256
`419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4`,
11,520,258,240 bytes, the old revision's second file, which that directory
holds as a hard link. The stock build and the old first file are not used.

**Arms and server.** `baseline-pr33778-mtp1207`,
`spec-mtpe-n1-pr33778-mtp1207`, `spec-mtpe-n2-pr33778-mtp1207` and
`spec-mtpe-n3-pr33778-mtp1207`, at each limit in one 4 x 4 Williams square
over the four passes, its rows' order drawn with seed 20261224, which no
earlier phase or draft uses (Schedule). The server is Phase M's: Phase A's
argv with Phase E's flags, q8_0 K/V, `-c 16384`, one slot, the default `-ub`,
each arm's argv that of Phase M's arm of the same name; depth 3 is Phase H's
depth-2 argv with `--spec-draft-n-max` 3. An arm's argv is the same at every
limit: the limit is the board's, not the server's. The requests are Phase H's:
temperature 0, seed 42, thinking at the template's default, `max_tokens` 512,
no `logprobs`, `cache_prompt` false, not streamed, one at a time after a
warm-up. Driver `bench/run_d.sh` with `D_RUN=k1`; report
`analysis/k_report.py`.

**Prompts.** `bench/prompts/h_prompts.jsonl`, sha256
`dd35b1ef2d325a3a9289d19b78c52b6e508d57673f9b997abeb7af1ed8b32a04`, Phase H's
100 prompts, sent in the file's order with Phase H's system message. Responses
stop at 512 tokens for three reasons: the 420 W arm-runs then repeat Phase M's
requests on these arms and sit beside them; longer responses would lengthen
every arm-run and leave fewer passes in the budget; and a response's energy
per token depends on its length, through the share of prefill and the size of
the K/V cache. Phase I found the tokens a step falling past 512 tokens, so
these figures do not stand for longer responses.

**Stock clocks.** Both clock offsets at 0 for the load pilot and the run, as
in Phases G to J, set, read back, checked and restored as Phase G's "Clock
state" says.

**Schedule.** 20 blocks in four passes, alternately descending (420, 350, 280,
250, 220 W) and ascending. A block holds the four arms' arm-runs at one limit,
one server each. At each limit the four arms run in the rows of the runner's
4 x 4 Williams square (`bench/retest_runner.py`, `williams_square`), one row a
pass, the rows' order drawn with the seed above for each limit in descending
order; `analysis/k2_predictions_output.md` lists the blocks. Every limit's
mean block is 10.5, the run's middle, so a drift linear in time cancels in
each limit's mean; at each limit every arm takes every position in its block
once and follows every other arm once; 420 W stands first and last.

The arm first in a block after a change runs right after the card has settled
(below), so it follows a cooling after a step down and a warming after a step
up. The draw is held to one more rule: at the four limits below 420 W the
pairs of arms first after a step down all differ, and each arm is first after
a step down exactly twice there. It was set in two steps, both before any
Phase K data. The first draw, the schedule of this section as first reviewed
(commit 6e65710), put no speculation and depth 3 first after every step down
at 350, 280 and 250 W; a rule over those three limits, each arm first after a
step down there once or twice, was then set (commit 0852877), and draw 6 was
the first to meet it. On review it was widened to the four limits, each arm
exactly twice (commit 2838132). Drawing again from the seed's own stream until
a draw meets a rule changes only how the schedule was reached. Draw 30 was the
first that met the wider rule. The draw, which `draw_schedule` and
`direction_problems` in `analysis/k2_predictions.py` carry out: the runner's
base rows over the arms in the order listed above, first row 0, 3, 1, 2, each
next row the previous one plus one modulo 4; one generator, Python's
`random.Random(20261224)`; a draw shuffles a copy of the base rows with its
`shuffle` for each limit in turn, 420, 350, 280, 250, 220 W; pass p takes the
limit's row (p - 1) modulo 4; a draw that breaks the rule is followed by the
next draw from the same generator.

Before block 1 the driver runs one warm-up arm-run, `baseline-pr33778-mtp1207`
at 420 W over the 100 prompts, about 5.8 min, whose requests are not analysed.
Phase M's first arm-run, `spec-mtpe-n1-pr33778-mtp1207`, started from a card
at 41 C, and the card's first 1 s sample within 2 C of its working temperature
(81 C) came 3.9 min after decoding began; the planning figures use Phase M's
blocks 1 to 9 for that reason.

**Settling after a change.** 16 blocks start at a limit other than the block
before's. In the probe the card's temperature and clocks moved for minutes
after a change: after setting 280 W from 420 W it went from 81 C at the last
sample before to 78 C at the first after, 1.6 s later, then to 72 C and from
1830 to 1845 MHz in 205 s, and stood at 72 C 300 s after; after setting 220 W
from 280 W it went from 72 C at the last sample before to 71 C at the first
after, 1.2 s later, then to 65 C and from 1575 to 1620 MHz in 196 s, and stood
at 65 C 300 s after. So after each change and its read-back the block's first
arm's server is started, warmed up and sent Phase H's prompts in the file's
order, its responses not analysed, until the 1 s temperatures over the last
120 s lie within 1 C of each other, highest less lowest, those 120 s all after
the settling's first request; the settling stops at that point or 300 s after
its first request, whichever comes first. The arm-run's first mark is sent
after the settling request in flight has returned. The settling's length and
its temperatures are recorded, and a block whose settling stopped at its cap
is described with it. The span lies after the server's start and warm-up
because those cool the card and its first requests warm it again: between
Phase M's adjacent arm-runs, a median of 17.5 s apart, the card cooled by 11
to 14 C, from its temperature at the end of the first arm-run to its lowest
within the gap and the minute after, and compared at its two ends alone, such
a dip and its recovery could read as settled. The probe's load ran on through
each change, so its times by this rule, 205 s and 196 s, do not test that. The
span is 120 s, not 60 s: over 60 s the probe would have settled after 72 s and
103 s, while its temperature still fell.

A crash or a hang while the card settles is recorded and reported by limit,
arm and class, outside the crash rule and outside any arm-run. A hang stops
the run, as in Phase M. After a crash the driver runs the block's crash gate,
starts the server again, warms it up and settles from the beginning: the span
and the cap both count from the new attempt's first request, so the arm-run
never starts on a server just restarted. A block's settling starts again after
a crash at most two times; a third crash during it stops the run, as a load
failure stops Phase M's. An arm-run's first mark is sent only after one whole
settling that nothing interrupted.

So in a block entered by a change the first arm-run runs on the server the
card settled with, and the block's other arm-runs each follow a server's stop
and start. At 420 and 220 W that position falls on two arms alone (no
speculation and depth 3 at 420 W, no speculation and depth 2 at 220 W), and at
the other limits on each arm once. The described reading of questions 1 and 3
without each block's first arm-run covers it.

**The limit.** Set only between arm-runs, with no server of the run alive: the
driver runs `sudo -n -k nvidia-smi -i 0 -pl W` and then reads `power.limit`,
`enforced.power.limit` and NVML's enforced limit until all three read W. It
reads them every 0.5 s for up to 15 s a try, three tries in all, and stops the
run when they never agree. The wait is needed: in the probe's first run
`power.limit` read the new value at once while the enforced value still read
the old one (280 and 420 after setting 280 W; 420 and 280 after setting 420 W,
three reads each within one second). In its second run every change agreed
within 0.54 s. Then, still with no server alive, the driver runs
`bench/gpu_state.sh --expect-zeroed GMAX,MMAX` with the block's limit, which
reads the enforced value too, so that stock clocks are checked at every block.
The runner reads the enforced value again before each arm-run's server starts
and after it stops, and the sampler records it once a second; an arm-run
counts only if every reading equals its block's limit. The driver records each
setting, each read and the time it took in `power.txt`. `bench/gpu_state.sh
--expect` reads `power.limit` and not the enforced value, and in the probe's
first run it passed while the enforced value still read 280 W; every check in
this phase reads both.

**Defaults.** Left as found: no locked clocks and no application clocks, the
fan under the driver's control, persistence mode as found. The boot service
sets 450 W at every boot (`HOST_CHANGES.log`), and every driver in `bench/`
refuses to start unless the limit is 420 W; every one but `bench/run_b.sh`
sets 420 W again at its end. Besides the offsets, the limit is the only
setting Phase K changes.

**Rules.** Phase M's "Rules" apply, with its resume, retry rounds by request,
crash classes P, D and O and crash rule, each MTP arm tested against no
speculation, with these changes:

- A request's server must name the #33778 build's commit, have its libraries
  and name the new file as the model it loads, and an MTP server must create
  its draft context against it, as in Phase M.
- A request unanswered within 120 s while its server lives is a hang, the same
  rule as Phase M's. Taken to 220 W at beta = 1, the longest request of Phase
  M's blocks 1 to 9 would take 7.2 s.
- Each retry runs at its request's limit, set, waited for and checked as above
  before its runner invocation starts, with no server alive, and after the
  same settling.
- After a crash the crash gate is `bench/gpu_state.sh --expect-zeroed` with
  the block's limit, which reads the enforced value; a failure stops the run,
  as in Phase G.
- The crash rule applies at each limit: an MTP arm fails it at a limit when
  its D and O crashes there, against no speculation's there, give a one-sided
  exact binomial p below 0.05, weighted by prompt tokens as in Phase G. A
  failing arm's comparisons at that limit are not judged and its predictions
  there are not scored. Crashes are reported by limit and class whatever the
  rule finds. Phases M and I ran at stock clocks with no Xid line; no cap
  below 420 W has run at stock clocks.
- A prompt is left out of every rate comparison if any counted request for it
  fails Phase A's 32-token or ending rule. A rate comparison needs, for each
  prompt kept, three of the four passes in which all of its requests counted;
  with more than ten of the 100 prompts left out or short of passes it is not
  judged. An energy comparison needs three passes in which every window it
  uses has a figure; a limit with fewer is not judged for it.

No verdict is computed from a run without `RUN_COMPLETE`, a pilot, a schedule
or a retry's manifest that differs from the registered one, a prompt file
whose sha256 differs from the one above, a build whose tree or libraries
differ from its record, a model file whose sha256 differs from the one above
or a server log or draft context that names another file, or a run that wrote
`OFFSETS_NOT_RESTORED` or `POWER_NOT_RESTORED`.

**Analysis.** A comparison within a limit is Phase M's estimator for the rate:
the log ratio of two arms' requests for a prompt in one pass, averaged over
the passes where both counted and then over prompts, with Phase A's prompt and
block terms and Welch-Satterthwaite degrees of freedom. For the energy per
token it is the log ratio of two windows in one pass, averaged over the
passes, with a t interval over them, passes less one degrees of freedom: two
arms at a limit, or one arm at two limits. Across limits, an arm at a limit is
paired with itself at 420 W, or at the other limit, in the same pass. Every
energy verdict, question 2's choice on energy and question 3's limit of least
energy among them, is computed from the counter and from the integral; it
stands when both readings give it, and when they differ there is no verdict,
which the report states. Families, Bonferroni within each, none across them:

- **Known negative:** for each arm, its rate in block 20 (420 W) over its rate
  in block 1 (420 W), per prompt, a 90 % t interval over prompts, which must
  lie within 0.99 to 1.01 for every arm (no correction: it holds only if all
  four do). It shows that the session's drift and one pair of arm-runs come to
  less than 1 %. If it fails for any arm, question 3 gives no verdicts and its
  estimates are reported; questions 1 and 2 compare arm-runs within a block
  and stand. The two ends' energy per token is described with its interval and
  gates nothing.
- **Question 1:** each of the six pairs at each limit, 99.83 % for the rate
  and the same for the energy per token, each family over its 30 comparisons:
  higher, lower, or not shown.
- **Question 2:** at each limit, Phase A's rule over depths 1 to 3, once on
  the rate and once on the energy per token. The reference is the depth with
  the best estimate, the highest rate or the least energy; a depth is near it
  unless it is shown more than 2 % worse, its ratio to the reference having a
  one-sided 97.5 % bound (Phase A's 95 %, Bonferroni over the two others) past
  0.98, an upper bound below 0.98 for the rate and a lower bound above 1 /
  0.98 for the energy; the choice is the smallest near depth. The rule is
  applied at each limit alone, as a choice with no correction across the
  limits. `phase_a` in `analysis/k2_predictions.py` applies it.
- **Question 3:** each arm at each limit below 420 W over itself at 420 W,
  99.69 % for the rate and the same for the energy per token, each over its 16
  comparisons: lower, higher, or not shown. The highest limit at which an
  arm's rate is shown lower is reported; whether a limit is shown depends on
  the arm's precision, which differs between the arms (Size and precision), so
  the arms are not compared on it. The limit of least energy is Phase A's rule
  over the five limits: the reference is the limit of least energy per token,
  a limit is near it unless its energy over the reference's has a one-sided
  98.75 % lower bound (Phase A's 95 %, Bonferroni over the four others) above
  1 / 0.98, and the choice is the highest near limit, the one that costs the
  least rate. `highest_shown` and `least_energy_limit` there apply them.
- **The readings:** described, not judged: each window's counter over its
  integral, their mean and range by limit and arm, and the windows outside the
  tolerance.

Two controls are described and not judged: whether each arm's text, reasoning
and answer, at a limit equals its text at 420 W in the same pass, which shows
that the limit changes the speed and the power and not the computation
(prediction 2; in Phase M each arm's text in blocks 2 to 9 was its block-1
text in 800 of 800 pairs); and whether each capped window's mean field-186
power lies at or below its limit. Described as well: every energy figure less
the floor; questions 1 and 3 without each block's first arm-run, which runs
right after the settling; each block's settling; power, SM and memory clocks,
temperature, the fan and the clock event reasons in decode windows, by arm and
limit; acceptance and tokens a step by arm and limit; crashes by limit, arm
and class; every Xid line.

**Decision.** None. Later phases keep 420 W, stock clocks, the #33778 build,
the new file and the depth Phases M and I set; their comparisons with Phases G
to J rest on 420 W. Every outcome below leaves the settings as they are, and
the README reports it:

- Depth 2 best on both the rate and the energy at every limit: the README says
  that depth 2 holds under these caps too.
- Another depth best at some limit, on either, 420 W included, where Phases M
  and I chose depth 2: the README reports it with the limit; a later phase
  that runs under a cap, or that revisits the depth, registers its choice from
  it.
- Question 2 not decided at a limit, by the crash rule, by more than ten
  prompts left out, by fewer than three passes of energy figures or by
  readings that disagree: the README says why.
- A limit below 420 W whose energy per token is shown lower while its rate is
  not shown more than 2 % lower (the rate's lower bound at question 3's level
  above 0.98): the README reports the trade-off. Running later phases at that
  limit would need a phase registered for it, since every comparison so far
  rests on 420 W.
- An arm failing the crash rule at a reduced limit: the README reports it with
  the crashes; nothing else follows here.
- Windows whose readings differ by more than the tolerance: their energy
  figures are left out, and a comparison left with fewer than three passes is
  not judged. If the windows of a limit fail it in more than one pass, the
  next step is a registered revision with an external meter before energy is
  read again at that limit.
- The known negative failing: question 3 gives no verdicts, and the next step
  is a registered rerun of the across-limit comparisons before anything else
  reads them.

**Predictions.** From `analysis/k2_predictions.py`, a derivation and not
evidence; the numbered list below is printed there word for word. Its model
takes each arm's decode-window power at 420 W in Phase M (P0) and L1's power
block: below P0 a cap L leaves the arm x = kappa L / P0 of that power, where
kappa, 0.992, is the share of the limit L1's capped invocations drew; the rate
falls to x ** beta and the decode windows' energy per token to x ** (1 - beta)
of their values at 420 W, with beta 0.272 to 0.604 from L1's two rounds at
220 W (0.437 from their means), the rest of a window's energy taken as
unchanged. Beta comes from 220 W and not 280 W because at 280 W the cap left x
= 0.878 and 0.888, a small log x against tg128's 4.1 % between rounds at an
unbound limit. L1 ran llama-bench on the old file with the offsets, and 250 W
lies between its limits. A direction is predicted where the model makes the
verdict at least 0.8 likely at every beta, each estimate's standard error
drawn as a t interval estimates it, se times the root of a chi-square over its
degrees of freedom, in the probabilities and in the simulations alike;
`analysis/k2_predictions_output.md` gives each probability.

1. The known negative holds for every arm.
2. At every limit below 420 W each arm's text, reasoning and answer, equals
   its text at 420 W in the same pass in at least 98 % of its (prompt, pass)
   pairs.
3. Every window's two readings agree within the tolerance, 0.4 %.
4. Question 1: depth 1 against no speculation, faster at every limit and less
   energy per token at every limit; depth 2 against no speculation, faster at
   every limit and less energy per token at every limit; depth 3 against no
   speculation, faster at every limit and less energy per token at every
   limit; depth 2 against depth 1, faster at every limit and less energy per
   token at every limit; depth 3 against depth 1, faster at every limit and
   less energy per token at every limit below 420 W; depth 3 against depth 2,
   more energy per token at 420 W. No other direction is predicted.
5. Question 2: Phase A's form gives depth 2 on the rate at every limit and on
   the energy per token at every limit.
6. Question 3: the rate of no speculation, depth 1 and depth 2 is lower than
   at 420 W at 280, 250 and 220 W; the rate of depth 3 is lower than at 420 W
   at every limit below 420 W; the energy per token of no speculation, depth 1
   and depth 2 is lower than at 420 W at 280, 250 and 220 W; the energy per
   token of depth 3 is lower than at 420 W at every limit below 420 W.
7. The highest limit at which the rate is shown lower than at 420 W is 350 W
   for depth 3; it is not predicted for no speculation, depth 1 and depth 2.
   The limit of least energy per token by Phase A's form over the limits is
   220 W for every arm.

Predictions 4 to 7 rest on a model fitted to two llama-bench invocations at
one limit with the offsets. The model has no turn within these limits: it puts
every arm's least energy per token at the lowest, 220 W, so a limit of least
energy above it refutes it. Under the model the depths' rate ratios to each
other are the same at every limit at which both are capped, since each keeps
its own share of its power, and depth 3, which draws the most, loses the most;
their energy ratios move a little, as the rest of a window's energy weighs
differently (depth 1 over no speculation 0.8049 at 350 W and 0.8078 at 220 W
at the middle beta). Prediction 7's highest limit shown lower is predicted
only where the model gives that limit, and no other, at least 0.8 likely at
every beta, by simulation. Prediction 2 is scored on the counts of (prompt,
pass) pairs in which both requests counted, and prediction 3 on every window
with both readings, whatever the families give. Any other prediction is not
scored when a comparison it uses is not judged or gives no verdict, or when it
involves an arm that fails the crash rule at that limit, with one exception:
in a run without verdicts prediction 1 alone is scored, on the known
negative's intervals, when the known negative was judged and the run's prompt
file, build and file are the registered ones.

**Size and precision.** Phase M's terms by prompt and block, over its blocks 1
to 9, stand for this run's; the energy terms come from its 1 s trace over each
arm-run, `power.draw`, which the probe put within 0.15 % of the counter over
windows of 60 s or more. With 100 prompts and four passes, question 1's
half-widths are, for the rate, 1.82 % (depth 1 over no speculation), 3.81 %
(depth 2 over no speculation), 5.41 % (depth 3 over no speculation), 2.35 %
(depth 2 over depth 1), 3.83 % (depth 3 over depth 1), 2.23 % (depth 3 over
depth 2); and for the energy per token, with three degrees of freedom (t
10.87), 4.99 %, 4.35 %, 4.05 %, 3.30 %, 3.08 %, 1.79 % in the same order.
Question 3's are, for the rate, 0.31 %, 1.28 %, 1.58 %, 0.40 %, and for the
energy, 4.30 %, 3.98 %, 2.83 %, 2.23 % (no speculation and depths 1, 2 and 3),
the rate with a prompt term of beta high times the log SD of each arm's decode
power over prompts. The known negative's 90 % half-widths are 0.06 %, 0.10 %,
0.11 %, 0.10 %, and it holds with nothing drifting with probability 1.000,
0.991, 0.959, 1.000. Energy per token is read per window, so its error has as
many degrees of freedom as passes less one: question 1's energy widths are
wide, and the depths' differences in energy are shown only where they are
large.

**Cost.** 20 blocks, 80 arm-runs, 8,000 requests, a warm-up arm-run, two floor
windows and 16 settlings: with each settling as long as the probe's longest by
the rule, 205 s, 8.23 h at the model's middle beta and 9.34 h at beta = 1, the
pessimistic case; with every settling at its cap, 9.76 h at beta = 1. That is
over the 9 h first aimed for and within the budget of 10 h, and nothing is cut
for it. A block takes 19.4 min at 420 W and 23.9 min at 220 W at the middle
beta, before settling. Eight passes, two squares at each limit, would take
19.37 h with every settling at its cap. The rule: whole squares at each limit,
the most passes within 10 h at beta = 1 with every settling at its cap. The
load pilot, crashes and retries add to it. No crash is planned for: Phase M's
10,000 requests and Phase I's 3,600 had none at stock clocks, but no cap below
420 W has run at stock clocks.

**Load pilot.** Before the run, `D_PILOT=load-k1`, with the offsets at 0. At
each of the five limits, in descending order and with no server alive, the
driver sets the limit, waits for it and checks the clocks as above, then
starts each of the four arms once with the run's argv, warms it up and sends
the first two of the 100 prompts, with the sampler and the counter's marks as
in the run; at the end it restores 420 W. The pilot does not settle the card.
A check then confirms what Phase M's control confirmed (each server's commit,
the libraries' sha256, the model file named in each server's log and each MTP
draft context, the MTP arms' logged `n_max`, `n_min`, `p_min` and
`backend_sampling`, a baseline that drafts nothing, peak memory at least
512 MiB under the 24,123 MiB CUDA reports, and stock clocks). It also confirms
the mechanism of the energy readings: every change of the limit agreed in all
three readings; the enforced value read each block's limit before and after
each arm-run and in every record of the sampler; the counter was read exactly
twice an arm-run, never between, and rose by a positive amount; both marks
were confirmed and the window's ends met the rule on CLOCK_MONOTONIC above;
and the card ended at 420 W with both readings and `bench/gpu_state.sh
--expect` passing. And it confirms that field 186 was read across each arm-run
with no gap above 0.25 s. A pilot arm-run lasts seconds, where the probe's two
readings parted by up to several per cent, so the pilot's ratio of the two
readings is described and gates nothing; the 0.4 % tolerance applies to the
run's windows alone. The pilot keeps counts and the checks' outcomes, not the
traces or timings, so that nothing from which a decode rate could be derived
is kept. A crash at a limit in the pilot is recorded and changes nothing else.
A failed check is a fault of the harness or the build: it is repaired and the
pilot run again; the pilot changes nothing else. The run accepts a pilot of
its own commit, or of an ancestor whose tree differs from the run's in this
file alone.

**Restore.** On every way out but SIGKILL the driver's EXIT trap, in this
order: ignores INT, TERM, HUP and PIPE; stops the runner's session and this
run's servers where they are (SIGSTOP); sets the clock offsets back to 100 and
800 and reads back the offsets alone, up to three tries; sets the limit back
to 420 W and waits for it as above, three tries, whether or not the offsets
came back; and only then runs `bench/gpu_state.sh --expect` once, which
requires both offsets as booted, the booted maximum clocks, the fan's state
and 420 W, read as power.limit and as the enforced value. The limit's setter
refuses while a server of the run is alive, with one exception: this restore,
while the servers are stopped. If the limit does not read back as 420 W in all
three readings, or `--expect` fails on the limit, the driver writes
`POWER_NOT_RESTORED`. If the offsets do not read back, or `--expect` fails on
anything else or does not finish, it writes `OFFSETS_NOT_RESTORED` with the
items `--expect` named. Both are written if both apply, and each holds the
command to run by hand. Then it ends the runner, its servers and the samplers,
the sampler last so that its record shows 420 W again, reads the kernel log
and releases the locks; only then, if either file was written, it removes
`RUN_COMPLETE` and exits 3. The restore needs no flag: every run that passed
its preflight sets 420 W in its EXIT trap and waits for it, whatever limit it
last set. A restart of the boot service during the run applies 450 W and the
offsets again: the sampler records the change, the arm-run under way does not
count, the next check of the card fails and stops the run, and the restore
then sets 420 W. A reboot ends the run with its driver and brings back 450 W,
which the next driver's preflight refuses. A driver killed outright, SIGKILL
included, cannot restore: the sampler checks its driver as the runner does
(`BENCH_DRIVER_PID` and the process's state in `/proc`); finding it gone, it
sets 420 W, waits for it as above, and writes in the run's directory what it
did and the command that sets the clock offsets back by hand, which it does
not set itself, then exits, so that the card is not left capped on a host
other people use. An NVML error does not stop the sampler before that restore.
A SIGTERM from the driver's own cleanup changes no limit. A limit set back by
hand is recorded in `HOST_CHANGES.log`. `bench/gpu_state.sh` takes the limit
it expects, 420 W unless told otherwise, and reads the enforced value beside
`power.limit`.

**What the harness must do.** Written out in `bench/K_HARNESS.md`:

- `D_RUN=k1` and `D_PILOT=load-k1` in `bench/run_d.sh` beside m1, i1 and j1:
  the four arms on the #33778 build and the new file, Phase M's server and
  requests, the 100 prompts, the schedule (20261224, four passes, the blocks
  and orders) checked against `analysis/k2_predictions_output.md`'s, a warm-up
  arm-run, the settling after each change, one runner invocation per block
  with the limit set before it, and retry rounds by request at each request's
  limit; the prompt file's and the record's sha256, the new file's form (``
  `path`, sha256 `hex`, N bytes ``) and the hang read from this section alone,
  from its `## Phase K:` heading to the next `## ` heading, each exactly once
  or the run refused.
- Check the new file and its second file in the new file's directory against
  their sha256 and sizes, without requiring the old first file or its
  directory.
- One command that sets the limit, `sudo -n -k nvidia-smi -i 0 -pl W`, the
  same string in the preflight, the run, the restore and the sampler (-k
  ignores sudo's cached credentials without clearing them). The preflight runs
  it with W = 420 once all three readings show 420 W, which changes nothing
  and shows that sudo runs exactly that command without a password, as the
  probe does: a sudoers rule matches the arguments too, and `sudo -l` would
  not show it, since whether listing asks for a password follows sudoers'
  listpw. Nothing in sudoers is read or changed.
- A function that sets the limit only when no server of this run is alive (the
  EXIT trap's restore, with the servers stopped, the one exception) and waits
  until `power.limit`, `enforced.power.limit` and NVML's enforced limit all
  read it, as above, at every change and at the restore, recording each
  reading and the wait in `power.txt`, stops the run when they do not agree,
  and at every change runs `bench/gpu_state.sh --expect-zeroed` with the
  block's limit before any server starts.
- `bench/gpu_state.sh` taking the expected limit, defaulting to 420 W, reading
  `enforced.power.limit` beside `power.limit` and naming either when it
  differs, with every in-run check and crash gate given the block's limit.
- The settling: after each change, the block's first arm's server, started and
  warmed up, sent Phase H's prompts until the rule above holds over a span
  after the settling's first request or its cap is reached, the requests kept
  apart from the arm-run's, the first mark sent after the request in flight
  returns, and the settling's length, temperatures and whether it reached its
  cap recorded with the block; a crash during it gated, the server restarted
  and the settling begun again with its span and cap counted from the new
  first request, at most two times a block, a third crash and a hang each
  stopping the run, each recorded by limit, arm and class outside the crash
  rule.
- The EXIT trap's order above: the offsets' restore reading back the offsets
  alone, the limit restored and waited for whether or not they came back, one
  `--expect` after both, `POWER_NOT_RESTORED` for the limit and
  `OFFSETS_NOT_RESTORED` for anything else `--expect` names or for an
  `--expect` that does not finish, the exit after the cleanup.
- A sampler in Python with ctypes on `libnvidia-ml.so.1`, on vCPU 11, as
  `analysis/diag/nvml_energy_reads.py` reads the card, field 186 read as its
  valueType says: field 186 every 0.1 s on a monotonic schedule, timed at the
  midpoint of the clock readings around the call, with NVML's own timestamp
  kept beside it and each change of the value marked. Once a second it records
  the set and enforced values of the cap, the SM and memory clocks, the
  temperature, the fan's speed, the performance state, the clock event reasons
  and the memory in use. It reads the energy counter only when a mark arrives,
  at once and beside a field-186 sample, records CLOCK_MONOTONIC before and
  after the read with the mark's label, and confirms the mark; line by line
  into the run's directory. It checks its driver as the runner does; when the
  driver is gone it sets 420 W, waits for it, records both and the manual
  command for the clock offsets, and exits, an NVML error not ending it first;
  on a SIGTERM it only exits.
- The sampler's 1 s record covering each whole arm-run with no gap over 2 s,
  an arm-run with an empty or broken record counting for nothing; the driver,
  while it waits for the runner, reads the record's last line once a second
  and stops the run when no line has come for 2 s, or the sampler's process is
  gone.
- The runner: each request's send and response times on CLOCK_MONOTONIC; the
  two marks around each arm-run's span, each waited for a bounded time, the
  second before the server is stopped; an arm-run whose mark was not confirmed
  in time kept for its rates and left without energy; the marks, their times
  and the enforced value before and after each arm-run in the arm-run's
  record; the driver writing the marks for the floor windows, after waiting
  for P8.
- A guard on this section's addenda narrowed to request limits and the hang:
  Phase M's guard would refuse any addendum that names a power limit beside a
  number of seconds. It refuses a number of seconds in a sentence of an
  addendum that also holds "request", "hang", "unanswered", "time out", "timed
  out", "timeout", "give up" or "wait", the seconds written as "s", "second"
  or "seconds".
- `bench/d_argv_check.py` and `analysis/d_report.py`'s `RUNS["k1"]` for the
  four arms, the new file, the 20 blocks and the seed.
- The report, `analysis/k_report.py`, with the metrics, families, rules,
  controls, described figures and predictions above, the heat by window and
  limit and each block's settling among them, which reproduces its output byte
  for byte from the run's directory.
- Tests with a fake `nvidia-smi` and a fake NVML that never touch the card: an
  enforced value that lags a change by some reads (waited for) and one that
  never follows (the run stopped); a limit read back otherwise by
  `power.limit` alone, by the enforced value alone and by NVML alone; the set
  refused while a server lives; the restore on every way out (a normal end, a
  refusal, INT, TERM, HUP, PIPE, a failed crash gate, a hang, SIGKILL of the
  driver) and `POWER_NOT_RESTORED` when it fails; an NVML error in the
  sampler's own restore; a crash in block 2 and one in the first capped block
  after a 420 W block, each ending with the card back at 420 W; the offsets
  restored while the card is still capped, without `OFFSETS_NOT_RESTORED`; the
  limit restored after a failed offset restore; `bench/gpu_state.sh` at every
  limit, with the enforced value lagging; the settling at its rule, at its
  cap, through a dip and recovery across the server's start, after a crash
  during it, and with a prompt that crashes every time it is sent (the run
  stopped at the third crash); the marks (two counter reads an arm-run, none
  between, each confirmed, the second before the server stops), a mark not
  confirmed, and windows whose ends break the rule on CLOCK_MONOTONIC; the
  sampler's sample times, a stalled sampler, and its restore of 420 W when its
  driver dies; a field value of each type and one refused; the sudo check; the
  schedule and the prompt list against the output's; every existing run's argv
  and requests unchanged. Tests over limits or arms loop over all five or all
  four, and each new guard has a mutation in `tests/mutate.py` that the suite
  kills.

**Not in this phase.** The stock build; the old file; depths above 3; thinking
off; requests in flight; long prompts; responses past 512 tokens; streaming;
limits above 420 W and below 220 W; the clock offsets; locked clocks; the
energy of the CPU, the memory and the host; an external power meter, and so
the sensor's own calibration.

### Phase K results, 2026-12-15

Run `results/k1_20261214_155230`, on main at eb8787c, after the load pilot
`results/pilot/kload_20261214_102906` on the same commit, which the driver's
control accepted (`k_control_check.txt`). The driver started at 15:52 on
2026-12-14; the blocks ran from 16:32:59 that day to 00:48:28 on 2026-12-15
(29,729 seconds, or 8.3 h, against the 8.23 to 9.76 h of "Cost"), and the
driver wrote `RUN_COMPLETE` at 00:49:01. Report:
`analysis/k_report_k1_20261214_155230.md` (`analysis/k_report.py`, which
reproduces it byte for byte from the run's directory). The run gives verdicts.

The load pilot passed its control (`k_control.json`): 40 requests answered,
two an arm at each of the five limits, none crashed, the memory peaked at
20,257 MiB, each of its 6 changes of the limit was read back, and its 20
windows each had both marks. Over its windows of a few seconds the counter
read 97.50 to 104.24 % of the field-186 integral, described, gating nothing,
as registered.

Before the blocks the driver hashed the new file's two splits against their
registered sha256 (`m_models_check.txt`), found the prompt file the registered
one (`h_prompts_check.txt`) and the builds without a difference from their
record (`h_builds_check.txt`). The card ran at stock clocks throughout. The
driver read the offsets as 100 and 800, set both to 0, read back 0 and 0,
recorded maximum clocks of 2,130 and 9,751 MHz and passed `bench/gpu_state.sh
--expect-zeroed 2130,9751 --limit 420`; at the end it restored +100 and +800,
read them back and passed `--expect --limit 420` (`offsets.txt`). The power
limit was changed sixteen times, before the blocks that begin at another limit
than the one before, each change read back, and was set to 420 W and read back
at the end (`power.txt`).

**Requests and crashes.** 8,000 of 8,000 requests counted: four arms, twenty
blocks, 100 prompts. Every one counted at its first attempt, so both retry
rounds had nothing to send, and no prompt was left out by the 32-token or
ending rule. No server crashed and nothing hung, in the blocks or while the
card settled: no P, D or O crash in any arm at any limit, and `kernel.log`
holds no Xid line ("-- No entries --"). The crash rule finds none of the three
MTP arms failing at any of the five limits (each 0 own crashes against no
speculation's 0).

**Known negative.** It holds: each arm's rate in block 20 over its rate in
block 1, both at 420 W, per prompt, with its 90 % interval within 0.99 to
1.01:

| arm | prompts | block 20 over block 1 | 90 % interval | within 0.99 to 1.01 |
|---|---|---|---|---|
| no speculation | 100 | 1.0003 | 0.9996 to 1.0010 | yes |
| depth 1 | 100 | 0.9976 | 0.9967 to 0.9985 | yes |
| depth 2 | 100 | 1.0041 | 1.0031 to 1.0051 | yes |
| depth 3 | 100 | 1.0009 | 1.0001 to 1.0018 | yes |

So question 3 gives verdicts. The two ends' energy per token, described and
gating nothing: the last block's window over the first's was 0.9930 to 1.0162
by the counter and 0.9917 to 1.0155 by field 186 across the four arms.

**Question 1** (each pair at each limit; 99.83 % intervals; the rate over
prompts and passes, the energy per token over passes, from the counter and
from the field-186 integral, a verdict on energy standing only when both
readings give it):

| comparison | rate | interval | rate verdict | energy, counter | energy, field 186 | passes | energy verdict |
|---|---|---|---|---|---|---|---|
| depth 1 against no speculation at 420 W | 1.2867 | 1.2638 to 1.3099 | faster | 0.8023 (0.7582 to 0.8489) | 0.8029 (0.7566 to 0.8520) | 4 | less energy per token |
| depth 1 against no speculation at 350 W | 1.2837 | 1.2607 to 1.3072 | faster | 0.7953 (0.7490 to 0.8445) | 0.7968 (0.7583 to 0.8374) | 3 | less energy per token |
| depth 1 against no speculation at 280 W | 1.2824 | 1.2593 to 1.3059 | faster | 0.7982 (0.7901 to 0.8064) | 0.7985 (0.7872 to 0.8101) | 4 | less energy per token |
| depth 1 against no speculation at 250 W | 1.2853 | 1.2615 to 1.3095 | faster | 0.7967 (0.7846 to 0.8090) | 0.7966 (0.7778 to 0.8160) | 4 | less energy per token |
| depth 1 against no speculation at 220 W | 1.2829 | 1.2590 to 1.3073 | faster | 0.7982 (0.7841 to 0.8125) | 0.7983 (0.7871 to 0.8096) | 4 | less energy per token |
| depth 2 against no speculation at 420 W | 1.4363 | 1.3830 to 1.4916 | faster | 0.7630 (0.7329 to 0.7943) | 0.7620 (0.7301 to 0.7953) | 4 | less energy per token |
| depth 2 against no speculation at 350 W | 1.4300 | 1.3763 to 1.4858 | faster | 0.7329 (0.7283 to 0.7376) | 0.7314 (0.7238 to 0.7392) | 4 | less energy per token |
| depth 2 against no speculation at 280 W | 1.4198 | 1.3664 to 1.4753 | faster | 0.7366 (0.7308 to 0.7424) | 0.7371 (0.7309 to 0.7433) | 4 | less energy per token |
| depth 2 against no speculation at 250 W | 1.4199 | 1.3659 to 1.4760 | faster | 0.7368 (0.7246 to 0.7492) | 0.7371 (0.7206 to 0.7539) | 4 | less energy per token |
| depth 2 against no speculation at 220 W | 1.4155 | 1.3616 to 1.4714 | faster | 0.7390 (0.7301 to 0.7480) | 0.7390 (0.7251 to 0.7533) | 4 | less energy per token |
| depth 2 against depth 1 at 420 W | 1.1163 | 1.0905 to 1.1426 | faster | 0.9510 (0.8927 to 1.0130) | 0.9491 (0.8818 to 1.0215) | 4 | not shown |
| depth 2 against depth 1 at 350 W | 1.1140 | 1.0882 to 1.1403 | faster | 0.9212 (0.8803 to 0.9640) | 0.9179 (0.9022 to 0.9338) | 3 | less energy per token |
| depth 2 against depth 1 at 280 W | 1.1071 | 1.0815 to 1.1333 | faster | 0.9228 (0.9136 to 0.9322) | 0.9230 (0.9063 to 0.9401) | 4 | less energy per token |
| depth 2 against depth 1 at 250 W | 1.1048 | 1.0787 to 1.1314 | faster | 0.9249 (0.9099 to 0.9401) | 0.9252 (0.9116 to 0.9390) | 4 | less energy per token |
| depth 2 against depth 1 at 220 W | 1.1033 | 1.0769 to 1.1304 | faster | 0.9259 (0.9088 to 0.9433) | 0.9258 (0.9027 to 0.9495) | 4 | less energy per token |
| depth 3 against no speculation at 420 W | 1.4534 | 1.3770 to 1.5340 | faster | 0.7918 (0.7687 to 0.8156) | 0.7927 (0.7626 to 0.8239) | 4 | less energy per token |
| depth 3 against no speculation at 350 W | 1.4418 | 1.3650 to 1.5229 | faster | 0.7367 (0.7299 to 0.7434) | 0.7370 (0.7235 to 0.7507) | 4 | less energy per token |
| depth 3 against no speculation at 280 W | 1.4321 | 1.3556 to 1.5129 | faster | 0.7415 (0.7349 to 0.7482) | 0.7422 (0.7318 to 0.7527) | 4 | less energy per token |
| depth 3 against no speculation at 250 W | 1.4312 | 1.3545 to 1.5122 | faster | 0.7424 (0.7347 to 0.7503) | 0.7419 (0.7296 to 0.7545) | 4 | less energy per token |
| depth 3 against no speculation at 220 W | 1.4275 | 1.3508 to 1.5086 | faster | 0.7446 (0.7379 to 0.7514) | 0.7451 (0.7364 to 0.7538) | 4 | less energy per token |
| depth 3 against depth 1 at 420 W | 1.1296 | 1.0873 to 1.1735 | faster | 0.9869 (0.9361 to 1.0404) | 0.9873 (0.9294 to 1.0488) | 4 | not shown |
| depth 3 against depth 1 at 350 W | 1.1231 | 1.0803 to 1.1677 | faster | 0.9265 (0.8773 to 0.9785) | 0.9250 (0.9137 to 0.9364) | 3 | less energy per token |
| depth 3 against depth 1 at 280 W | 1.1168 | 1.0741 to 1.1611 | faster | 0.9290 (0.9273 to 0.9306) | 0.9295 (0.9212 to 0.9378) | 4 | less energy per token |
| depth 3 against depth 1 at 250 W | 1.1135 | 1.0709 to 1.1578 | faster | 0.9319 (0.9255 to 0.9384) | 0.9313 (0.9209 to 0.9418) | 4 | less energy per token |
| depth 3 against depth 1 at 220 W | 1.1127 | 1.0692 to 1.1580 | faster | 0.9329 (0.9104 to 0.9561) | 0.9333 (0.9131 to 0.9540) | 4 | less energy per token |
| depth 3 against depth 2 at 420 W | 1.0119 | 0.9901 to 1.0342 | not shown | 1.0378 (1.0037 to 1.0730) | 1.0402 (0.9988 to 1.0833) | 4 | the readings differ (counter higher, field 186 not shown) |
| depth 3 against depth 2 at 350 W | 1.0082 | 0.9861 to 1.0309 | not shown | 1.0051 (0.9944 to 1.0158) | 1.0076 (0.9997 to 1.0156) | 4 | not shown |
| depth 3 against depth 2 at 280 W | 1.0087 | 0.9866 to 1.0313 | not shown | 1.0066 (0.9972 to 1.0161) | 1.0070 (0.9924 to 1.0217) | 4 | not shown |
| depth 3 against depth 2 at 250 W | 1.0079 | 0.9854 to 1.0310 | not shown | 1.0076 (0.9901 to 1.0255) | 1.0066 (0.9859 to 1.0277) | 4 | not shown |
| depth 3 against depth 2 at 220 W | 1.0085 | 0.9863 to 1.0312 | not shown | 1.0076 (0.9973 to 1.0180) | 1.0081 (0.9982 to 1.0182) | 4 | not shown |

On the rate, every depth was faster than no speculation at every limit: depth
1 at 1.2824 to 1.2867 of its rate, depth 2 at 1.4155 to 1.4363 and depth 3 at
1.4275 to 1.4534. Depths 2 and 3 were faster than depth 1 at every limit, at
1.1033 to 1.1163 and 1.1127 to 1.1296. Depth 3 against depth 2 was not shown
faster or slower at any limit (1.0079 to 1.0119).

On the energy per token, every depth took less than no speculation at every
limit: by the counter, depth 1 0.7953 to 0.8023 of it, depth 2 0.7329 to
0.7630 and depth 3 0.7367 to 0.7918. Depths 2 and 3 took less than depth 1 at
every limit below 420 W (0.9212 to 0.9259 and 0.9265 to 0.9329); at 420 W
neither was shown either way (0.9510 and 0.9869). Depth 3 against depth 2 was
not shown either way below 420 W (1.0051 to 1.0076); at 420 W the two readings
differ, the counter's interval above 1, 1.0037 to 1.0730 around 1.0378, and
the integral's across it, 0.9988 to 1.0833 around 1.0402, so there is no
verdict.

**Question 2.** Phase A's rule gives depth 2 on the rate and on the energy per
token at each of the five limits, from each reading.

**Question 3** (each arm at each limit below 420 W against itself at 420 W in
the same pass; 99.69 % intervals):

| comparison | rate | interval | rate verdict | energy, counter | energy, field 186 | passes | energy verdict |
|---|---|---|---|---|---|---|---|
| no speculation at 350 W against 420 W | 0.9990 | 0.9926 to 1.0055 | not shown | 0.9784 (0.9475 to 1.0103) | 0.9783 (0.9474 to 1.0102) | 4 | not shown |
| no speculation at 280 W against 420 W | 0.9725 | 0.9709 to 0.9742 | slower | 0.8110 (0.7901 to 0.8324) | 0.8106 (0.7893 to 0.8326) | 4 | less energy per token |
| no speculation at 250 W against 420 W | 0.9430 | 0.9346 to 0.9514 | slower | 0.7474 (0.7334 to 0.7616) | 0.7478 (0.7394 to 0.7564) | 4 | less energy per token |
| no speculation at 220 W against 420 W | 0.9003 | 0.8994 to 0.9013 | slower | 0.6898 (0.6721 to 0.7080) | 0.6896 (0.6746 to 0.7049) | 4 | less energy per token |
| depth 1 at 350 W against 420 W | 0.9967 | 0.9849 to 1.0087 | not shown | 0.9709 (0.8462 to 1.1139) | 0.9717 (0.8531 to 1.1069) | 3 | not shown |
| depth 1 at 280 W against 420 W | 0.9693 | 0.9593 to 0.9794 | slower | 0.8068 (0.7750 to 0.8400) | 0.8062 (0.7699 to 0.8443) | 4 | less energy per token |
| depth 1 at 250 W against 420 W | 0.9420 | 0.9411 to 0.9428 | slower | 0.7421 (0.7187 to 0.7664) | 0.7420 (0.7111 to 0.7742) | 4 | less energy per token |
| depth 1 at 220 W against 420 W | 0.8977 | 0.8804 to 0.9153 | slower | 0.6863 (0.6594 to 0.7142) | 0.6856 (0.6573 to 0.7152) | 4 | less energy per token |
| depth 2 at 350 W against 420 W | 0.9947 | 0.9867 to 1.0027 | not shown | 0.9399 (0.9246 to 0.9555) | 0.9391 (0.9206 to 0.9579) | 4 | less energy per token |
| depth 2 at 280 W against 420 W | 0.9614 | 0.9555 to 0.9672 | slower | 0.7830 (0.7662 to 0.8001) | 0.7841 (0.7620 to 0.8069) | 4 | less energy per token |
| depth 2 at 250 W against 420 W | 0.9323 | 0.9288 to 0.9358 | slower | 0.7218 (0.7078 to 0.7360) | 0.7233 (0.7123 to 0.7345) | 4 | less energy per token |
| depth 2 at 220 W against 420 W | 0.8873 | 0.8808 to 0.8939 | slower | 0.6682 (0.6495 to 0.6873) | 0.6688 (0.6457 to 0.6927) | 4 | less energy per token |
| depth 3 at 350 W against 420 W | 0.9910 | 0.9872 to 0.9949 | slower | 0.9103 (0.8994 to 0.9213) | 0.9096 (0.8990 to 0.9203) | 4 | less energy per token |
| depth 3 at 280 W against 420 W | 0.9583 | 0.9505 to 0.9661 | slower | 0.7595 (0.7499 to 0.7692) | 0.7590 (0.7465 to 0.7718) | 4 | less energy per token |
| depth 3 at 250 W against 420 W | 0.9286 | 0.9240 to 0.9331 | slower | 0.7008 (0.6904 to 0.7113) | 0.7000 (0.6852 to 0.7151) | 4 | less energy per token |
| depth 3 at 220 W against 420 W | 0.8843 | 0.8791 to 0.8895 | slower | 0.6487 (0.6403 to 0.6573) | 0.6482 (0.6385 to 0.6580) | 4 | less energy per token |

On the rate, no speculation and depths 1 and 2 were shown slower than at 420 W
at 280, 250 and 220 W, and not shown either way at 350 W; depth 3 was shown
slower at every limit below 420 W. So the highest limit at which the rate is
shown lower is 280 W for no speculation and depths 1 and 2, and 350 W for
depth 3; as registered, the arms are not compared on it, since it depends on
each arm's precision. At 220 W the arms kept 0.8843 to 0.9003 of their rate at
420 W.

On the energy per token, every arm took less than at 420 W at 280, 250 and
220 W; at 350 W depths 2 and 3 took less (0.9399 and 0.9103 by the counter),
and no speculation and depth 1 were not shown either way. At 220 W the arms
took 0.6487 to 0.6898 of their energy per token at 420 W by the counter and
0.6482 to 0.6896 by field 186. The limit of least energy per token, by Phase
A's rule over the limits, is 220 W for every arm, the lowest limit run, from
each reading.

**What follows.** No decision follows from this phase: later phases keep
420 W, stock clocks, the #33778 build, the new file and the depth Phases M and
I set. Of the outcomes "Decision" lists, two apply. Depth 2 is the choice on
both the rate and the energy per token at every limit, so depth 2 holds under
these caps too. And there is a trade-off at 350 W for depth 2 and depth 3: the
energy per token shown lower than at 420 W while the rate is not shown more
than 2 % lower, its lower bound at question 3's level above 0.98 (0.9867 and
0.9872). Running later phases at that limit would need a phase registered for
it, since every comparison so far rests on 420 W. No arm fails the crash rule,
the known negative holds, and question 2 is decided at every limit.

**The readings.** 79 of the 80 windows have their counter within 0.4 % of
their field-186 integral. One does not: depth 1 at 350 W in block 9, counter
92597.9 J against 92184.7 J, a ratio of 1.0045. Its energy figure is left out,
so the three comparisons of depth 1 at that limit in question 1 and depth 1's
in question 3 rest on three passes, the fewest a comparison is judged on. No
limit has windows outside the tolerance in more than one pass, so the
registered revision with an external meter is not called for. By limit and
arm, the mean difference of the counter from the integral ran from -0.14 to
+0.19 %.

**Controls, described.** Each arm's text at every limit below 420 W was its
text at 420 W in the same pass in all 400 (prompt, pass) pairs. No capped
window's mean field-186 power lay above its limit.

**Predictions.**

| prediction | result |
|---|---|
| 1. the known negative holds for every arm | hit |
| 2. each arm's text at every limit below 420 W equals its text at 420 W in the same pass in at least 98 % of its pairs | hit: 400 of 400 pairs for every arm at every limit |
| 3. every window's two readings agree within 0.4 % | missed: 79 of 80 windows within 0.4 % |
| 4. question 1's directions | missed: 48 hit, 1 missed, 1 not scored: depth 2 against depth 1 at 420 W, energy not shown |
| 5. question 2 gives depth 2 on the rate and on the energy per token at every limit | hit: 10 hit, 0 missed, 0 not scored |
| 6. question 3's directions | hit: 26 hit, 0 missed, 0 not scored |
| 7. the highest limit with the rate shown lower is 350 W for depth 3; the limit of least energy per token is 220 W for every arm | hit: 5 hit, 0 missed, 0 not scored |

Prediction 3 missed on the one window outside the tolerance, by 1.0045 against
a bound of 1.0040. Prediction 4 missed on one of its directions: depth 2 was
predicted to take less energy per token than depth 1 at 420 W, and that was
not shown (0.9510 by the counter, 0.8927 to 1.0130); 48 of its directions hit,
and one, depth 3 taking more than depth 2 at 420 W, is not scored, the
readings differing there. Predictions 1, 2, 5, 6 and 7 hit. The model had put
every arm's least energy at the lowest limit, and that is what the run gives;
it says nothing about limits below 220 W.

**Described, not judged.** The energy figures are NVML's, the card's own
counter and its power field, with no external meter: they are read as ratios
between arms and limits within this run, and the joules are not calibrated. By
the counter, no speculation took 2.9720 J a token at 420 W and 2.0501 at
220 W, and depth 2 2.2675 and 1.5150. The floor, field 186's mean over 30 s at
P8 with no server, was 32.8 W before the warm-up and 35.7 W after the last
block. The report gives every energy figure beside itself less the floor times
its span, and each request's decode window as read and with its ends moved
half a second either way. In the requests' decode windows the card drew 353.4,
356.3, 369.4 and 382.9 W at 420 W for no speculation and depths 1, 2 and 3,
against Phase M's 352.1, 358.7, 371.2 and 380.4, with the power-cap reason set
in 40 to 55 of an arm's 931 to 1,262 one-second samples; under each lower
limit every arm drew within 2 % of the limit, 344.2 to 345.3 W at 350, 278.4
to 278.6 W at 280, 248.8 to 249.2 W at 250 and 219.2 to 219.3 W at 220. The
mean SM clock was 1919.4 to 1920.9 MHz at 420 W and 1518.7 to 1618.4 MHz at
220 W, the lower the deeper the arm; the mean temperature 79.4 to 80.6 C at
420 W and 65.2 to 65.9 C at 220 W; no thermal or power-brake reason was set.
Each depth's share of drafted tokens accepted was the same at every limit:
0.7653 at depth 1, 0.6375 at depth 2 and 0.5367 at depth 3. Of the sixteen
settlings after a change of the limit, five stopped at their cap and the
others settled by the rule; none crashed. Without each block's first arm-run
every pair of question 1 keeps two passes of four; the rate estimates moved by
at most 0.0030 in question 1 and 0.0019 in question 3, and with two passes the
energy intervals say nothing. Without speculation the rate at 220 W was 0.9003
of its rate at 420 W; L1's llama-bench, on the old file with the clock
offsets, had kept 0.853: another tool and another session, not a comparison
this phase makes.

**Limits.** One session, on this card with driver 610.43.02, at stock clocks,
with 420 W the card's default limit; the board's energy alone, not the CPU's,
the memory's or the host's. The sensor's calibration is not checked, as "Not
in this phase" says. Energy per token is read per window, so an energy
comparison has three degrees of freedom or two. Nothing ran below 220 W or
above 420 W, with thinking off, with requests in flight, on long prompts or on
the old file.

## Phase N: Qwen4 against Qwen3.6, with and without MTP, on one build

Registered 2026-12-15, after the results of Phases M, I and J and before Phase
K's were added to this file, and before any Phase N data: no Phase N run,
smoke test or pilot had taken place when this was first committed, no Qwen3.6
file had been loaded on this host, and the build below had not been made here.
The harness is written after this text; what it must do is listed under "What
the harness must do". Every planning figure below is printed by
`analysis/n_predictions.py`, whose output is
`analysis/n_predictions_output.md`, and `python3 analysis/n_predictions.py
--section` prints this section whole. What the two model files hold is read
from their GGUF headers by `analysis/diag/n_files.py`, whose record is
`docs/weights/n_files.json`. Any later revision is listed at the end of this
section with what had run by then.

**Why.** Every phase so far measured Qwen4-35B-A3B alone. Its predecessor,
Qwen3.6-35B-A3B, was measured on another RTX 3090 and host by the qwen3.6
repository (github.com/thc1006/qwen3.6-speculative-decoding-rtx3090, cited
here at commit 869c5ea784961a1c8a76bda0f51a7ac1d36660c1), with another build,
file and workload. This phase asks how the two models compare on this host, on
current llama.cpp, each without speculation and with MTP.

**Questions.** On one build, one request at a time, thinking on, streamed, at
stock clocks and 420 W, on Phase H's 100 prompts with responses of up to 2,048
tokens:

1. Q1: Qwen4's decode rate against Qwen3.6's, both without speculation.
2. Q2: within each model, MTP at depths 2 and 3 against the same model without
   speculation, and each model's setting by Phase A's rule over the two
   depths.
3. Q3: Qwen4 at its setting against Qwen3.6 at its setting.
4. Q4: the difference of the two models' MTP gains at their settings, a
   difference in differences. It compares these two files' MTP layers, which
   unsloth quantised differently ("The files"), not the two models' heads at
   equal precision.

None of the answers changes a setting of later phases (Decision).

**The build.** Upstream llama.cpp at commit
4897f076248f6198d9d1f0679f5c2219156f9aa8 (2026-12-14), as `gh api
repos/ggml-org/llama.cpp/commits/master` gave it, for every arm of both
models; not the #33778 build of Phases H to K. The comparison is meant for
current software, and the #33778 build lacks upstream changes made for these
models since, among them a105b1924 (#33702), which computes Qwen4's MTP
`eh_proj` as one product over all streams and tokens; a8fd0643e (#33707),
which fuses three of Qwen4's hyper-connection operations in CUDA; e4a2ac751
(#34052), which fuses the hyper-connection pre and post weights in CUDA;
d820375bd (#34164), which computes Qwen4's per-layer embedding convolution
directly; 4f9c6e7bf (#33868), which fuses steps of the Gated DeltaNet layers
both models use, in CUDA. This commit holds #33778 and every flag of the argv
below, read in `common/arg.cpp` at it, and `src/models/qwen35moe.cpp` at it
builds Qwen3.6's MTP graph, so `--spec-type draft-mtp` applies to both files;
the load pilot is the first run of either. The harness builds it with Phase
H's build steps and writes its record,
`docs/builds/4897f0762-upstream.PROVENANCE.txt`, before the pilot; a dated
addendum to this section gives the record's sha256 and the build's tree, and
the driver reads them from there and refuses without them. Earlier phases'
decisions stand as made on the #33778 build. This phase's Qwen4 rates are not
Phase I's: the build differs, and the two are set side by side only as
described below. The results describe this build; a later build may change
each model's rates differently. One reading the build change may bear on,
untested here: Phase J's MTP arms took longer to process the prompt than its
baseline, 34.5 against 31.5 s at 113,664 tokens and 19.3 against 17.7 s at
65,536 (`analysis/j_report_j1_20261213_055404.md`), and a105b1924, absent from
that build, changes how Qwen4's MTP layer handles many tokens at once; whether
it accounts for part of that is an inference, not a finding.

**The files.** Both are unsloth's UD-IQ4_XS quantisations, with the MTP layer
inside the file. Qwen3.6: `models/qwen36-mtp/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf`,
sha256 `df27a780435b7b45c2597536112ea3cb091f8544c3d0c3318d9f4258b31f7adf`,
18,209,036,576 bytes, `unsloth/Qwen3.6-35B-A3B-MTP-GGUF` at revision
5bc3e238d916f48a861bac2f8a1990a0e9b7e98d; its sha256 is the LFS object id
Hugging Face records for the file, and its size the listed one. It has the
same name as the file of `unsloth/Qwen3.6-35B-A3B-GGUF`, which has no MTP
layer, and is kept in its own directory. Qwen4: Phase M's new file,
`models/UD-IQ4_XS-mtp1207/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf`, sha256
`9ac1d6d207656af457571f7acd06896f0af1a71c40cd14ea1c99d2c1d2bd1832`,
20,516,282,464 bytes; its second file, in the same directory, is
`models/UD-IQ4_XS-mtp1207/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf`, whose
sha256 is `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4`
and size 11,520,258,240 bytes. The headers: architectures qwen35moe and
qwen4exp, 41 blocks each, of which the last is the MTP layer
(`nextn_predict_layers` 1 in both).

The name is shared and the recipe is not. Bits per weight, by group of
tensors, Qwen3.6 against Qwen4: routed experts 3.78 against 4.33; attention
and linear attention 8.59 against 6.85; shared expert 8.52 against 8.52;
embeddings and output 7.53 against 6.03; the MTP layer 4.02 against 5.53.
Qwen3.6's routed gate and up experts are IQ3_S in 39 of its 40 main layers;
Qwen4's are IQ4_XS in 40 of 40. Qwen3.6's MTP layer holds 20 tensors in BF16,
F32, Q3_K, Q4_K and Q8_0, its attention, shared expert and `nextn.eh_proj` in
Q8_0 and its routed experts in Q3_K and Q4_K; Qwen4's holds 30 in BF16, F32
and Q5_K, its routed experts and `nextn.eh_proj` in Q5_K. Qwen4 also has
hyper-connection weights and per-layer embeddings (4.51 bits per weight),
whose token table it reads on the CPU for every token; Qwen3.6 has neither.
The two vocabularies are one: the same 248,320 tokens and 247,587 merges, and
pre-tokenizers this build maps to one type (`src/llama-vocab.cpp` 2609 to 2616
at its commit), so a generated token is the same unit in both rates. They do
not tokenise alike: for Qwen4 alone the build sets `ignore_merges` (line
2615), so the same prompt may come to a different number of tokens, and
Qwen4's template adds its own system turn; each model's prompt tokens are
described.

What the files allow concluding: which of these two files decodes faster on
this host, build and workload, and how much MTP gains on each. Not: which
model is faster at equal quantisation, since Qwen3.6's file spends fewer bits
on its routed experts and more on its attention; nor anything about the
quality of either model's text, which no verdict reads; nor how either model's
MTP head would do at another precision.

**Arms.** Six, every one on the build above: `baseline-u4897f07-qwen36`,
`spec-mtpe-n2-u4897f07-qwen36` and `spec-mtpe-n3-u4897f07-qwen36` on Qwen3.6's
file, `baseline-u4897f07-mtp1207`, `spec-mtpe-n2-u4897f07-mtp1207` and
`spec-mtpe-n3-u4897f07-mtp1207` on Qwen4's. The server is Phase I's: q8_0 K/V,
`-c 16384`, one slot, the default `-ub`. After the binary and without `-m`,
`--host` and `--port`, Phase I's Qwen4 servers ran `-t 8 -tb 8 --parallel 1
-ngl 999 -c 16384 --jinja -fa on -ctk q8_0 -ctv q8_0 --no-webui -lv 4 --fit
off -ot per_layer_token_embd=CPU --load-mode none --lazy-mode off -cram 0
--no-cache-prompt -ctkd f16 -ctvd f16 --spec-draft-p-min 0
--spec-draft-sampling greedy`, at depth 2 adding `--spec-draft-n-max 2
--spec-draft-n-min 1 --spec-type draft-mtp`, and at depth 3 the same with
`--spec-draft-n-max 3`. Each Qwen4 arm runs that argv; a Qwen3.6 arm runs its
Qwen4 counterpart's without `-ot per_layer_token_embd=CPU`, which places
Qwen4's per-layer token table and names no tensor of Qwen3.6, with `-m` naming
Qwen3.6's file; nothing else differs. Driver `bench/run_d.sh` with `D_RUN=n1`;
report `analysis/n_report.py`.

Why depths 2 and 3. Depth 2 is Qwen4's setting (Phases M and I), and depth 3
was the highest estimate in both, not shown faster than depth 2. For Qwen3.6,
the qwen3.6 repository measured depths 1, 2, 4 and 8
(v4_audit_2026_08_25/README.md 841 to 846) and found depth 2 the fastest of
them, depth 4 at +2.0 % in its replication (v4_audit_2026_08_25/README.md
1173); it did not run depth 3, which this phase does. Why MTP for Qwen3.6, and
not the speculation that repository found fastest, DFlash at depth 2 (+26.3 %,
README.md 157): DFlash needs a converted drafter, and it is not what Qwen4
runs. An external draft model was slower than none in that repository's every
setting, 65.5 % slower at its best (ERRATA.md 659). Its figures here are
context and the source of one prediction; they are not compared with this
run's.

**Thinking and the template.** The requests carry no template variable, so
each model thinks as its template does by default, and both templates open the
answer with `<think>` (`n_files.json`, `generation_opening`): thinking is on
for both, as in every phase of this repository. Qwen4's template also writes a
system turn of its own, "Reasoning effort is set to high.", before the
request's system message, and Qwen3.6's does not (`rendered`); that is Qwen4's
default too. The prompts, the system message, the request body and the cap of
2,048 tokens are the same for both, and the cap counts reasoning and answer
alike.

**Stock clocks.** As in Phases G to K: both clock offsets at 0 for the load
pilot and the run, set, read back, checked and restored as Phase G's "Clock
state" says, at the power limit of 420 W.

**Prompts and requests.** `bench/prompts/h_prompts.jsonl`, sha256
`dd35b1ef2d325a3a9289d19b78c52b6e508d57673f9b997abeb7af1ed8b32a04`, Phase H's
100 prompts, sent in the file's order with Phase H's system message. Phase I's
request body: temperature 0, seed 42, thinking at the template's default, no
`logprobs`, `cache_prompt` false, `max_tokens` 2048, `"stream": true`,
`"stream_options": {"include_usage": true}` and `"timings_per_token": true`,
one request at a time after a warm-up. Phase I's "What a streamed response
carries" and its first two rules, the hang and when a streamed request counts,
apply as written. They describe the #33778 build's format, and the server's
files that write it have changed since; if the pilot finds this build's format
other than that, a dated revision says so before the reader changes. Why 2,048
tokens: at 512 the responses of 47 and 44 of Phase M's 100 prompts ended with
answer text (no speculation and depth 2), at 2,048 92 and 94 of Phase I's, the
same in every block of each run, so that the time to the answer and the share
of responses that end can be read.

**Schedule.** One 6 x 6 Williams square, six blocks: the runner's rows over
the arms in the order listed above (`bench/retest_runner.py`,
`williams_square`), shuffled with Python's `random.Random(20261225)`, a seed
no earlier phase or draft uses. `analysis/n_predictions_output.md` lists the
blocks. A second square would take as long again, past the 8 h aimed for at
every bound in "Cost", so none is run.

**Rules.** Phase I's "Rules", as its revision of 2026-12-12 states them,
apply, with its resume, retry rounds, crash classes P, D and O and crash rule,
each MTP arm tested against its own model's baseline, with these changes:

- A request's server must name the build's commit, have its libraries and name
  its arm's file as the model it loads, with the architecture that file's
  header gives; an MTP server must create its draft context against its arm's
  file.
- A request unanswered within 120 s while its server lives is a hang, the same
  rule as Phase I's.
- A prompt is left out of every comparison if any counted request for it fails
  Phase A's 32-token or ending rule. A comparison needs, for each prompt kept,
  5 of the 6 blocks in which every request it uses counted; with more than 10
  of the 100 prompts left out or short of blocks it is not judged.

No verdict is computed from a run without `RUN_COMPLETE`, a pilot, a manifest
of the square or a retry that differs from the registered one, a prompt file
whose sha256 differs from the one above, a build whose commit, tree or
libraries differ from its record, a model file whose sha256 differs from the
one above, or a server log or draft context that names another file; and none
but the known negative's when the known negative fails or is not judged.

**Analysis.** Rate: `predicted_n / predicted_ms` from a request's final
`timings`, the whole response, as in Phase I. Each comparison is Phase H's
estimator: the log ratio of two arms' requests for a prompt in one block,
averaged over the blocks where both counted and then over prompts, with Phase
A's prompt and block terms and Welch-Satterthwaite degrees of freedom; each
prompt weighs the same. At temperature 0 MTP changes the text: in Phase I 6 of
the 100 prompts and in Phase M 6 had the same text without speculation and at
depth 2, so a per-prompt ratio compares two token sequences that differ, as in
every phase since A, and across the two models it always does. Families,
Bonferroni within each, none across them:

- **Known negative:** within each arm, a prompt's text, reasoning and answer,
  across the blocks where its request counted. A pair of arm and prompt is
  judged with at least 5 such blocks, and differs when its texts are not all
  the same. The known negative holds when the pairs that differ are at most
  1 % of those judged, and is not judged when more than 10 prompts of an arm
  are not. Under greedy decoding the same server gives the same text: in Phase
  I and Phase M every arm's text was the same in every block at every prompt.
  A failure shows that this build or harness does not compute the same thing
  twice, and then no other verdict is computed (Decision).
- **Q1:** `baseline-u4897f07-mtp1207` against `baseline-u4897f07-qwen36`,
  95 %: Qwen4 faster, slower, or not shown.
- **Q2:** within each model, depth 2 and depth 3 against its own no
  speculation, 98.75 % (Bonferroni over the four): faster, slower, or not
  shown; a depth is eligible when its lower end lies above 1.01. Each model's
  setting by Phase A's rule: the reference is the eligible depth with the
  higher estimate; depth 2 is chosen unless depth 3 is the reference and depth
  2 is shown more than 2 % slower than it, its ratio to depth 3 having a
  one-sided 97.5 % upper bound below 0.98 (Phase A's 95 %, Bonferroni over the
  two models); one eligible depth alone is the setting; with neither, the
  setting is no speculation. `choose` in `analysis/n_predictions.py` applies
  it.
- **Q3:** Qwen4's setting's arm against Qwen3.6's, 95 %: Qwen4 faster, slower,
  or not shown. Qwen4 is faster than Qwen3.6 both without speculation and at
  their settings when Q1 and Q3 both show it faster, and slower at both when
  both show it slower, an intersection-union reading that needs no correction
  for the two. Each model's setting is chosen on this run's data, which
  favours the arm chosen; Q3 is read with that in mind.
- **Q4:** when both settings are MTP depths, per prompt and block, the log
  ratio of Qwen4's setting's arm to its no speculation less the same for
  Qwen3.6, over the blocks in which all four requests counted, 95 %: Qwen4's
  gain larger, smaller, or not shown. Not judged when either setting is no
  speculation. The depths compared were chosen on this run's data, which
  favours each model's gain; the difference of two gains so chosen is read
  with that in mind.

A comparison with an arm that fails the crash rule is not judged.

Described, not judged: each comparison over pooled rates, each arm's tokens
over its decode time summed over its requests, beside the per-prompt estimate,
since the two differ (depth 2 over no speculation, Phase I 1.4392 per prompt
and 1.3605 pooled; Phase M 1.4338 and 1.3930); the time from sending a request
to its first streamed token (from its steps), to its first answer chunk (the
first chunk whose answer text is not empty once whitespace is stripped, after
the last reasoning chunk; none if there is no such chunk) and to its last
reasoning chunk, and its whole time; each model's prompt tokens; because Q1
and Q3 compare responses of different lengths, each such comparison over the
first k tokens of both responses, k the fewer either generated for that
prompt, each response read up to the end of the first step that reaches k, as
Phase I places a window's end, beside each model's response lengths; the
responses that ended with answer text, by arm and kind; for the ten GSM8K
prompts, the response's answer under two readings, and for the ten HumanEval
prompts, whether the response's code passes the dataset's tests (below), and
the time per correct response under each reading; the share of prompts whose
text is the same at each depth as without speculation, within each model;
acceptance by draft position and tokens a step; peak memory on the card; each
Qwen4 arm's rate against Phase I's arm of the same depth, per prompt, a change
of build and session together; the files' bits per weight; every comparison by
kind and over the prompts whose every response ended; clocks and power in
decode windows; crashes by arm and class; every Xid line.

The grading reads the sources `bench/prompts/H_PROMPTS_SOURCE.txt` pins, each
checked against its sha256 and each prompt's line against its
`source_line_sha256` before use; `docs/prompts/n_answers.json`
(`analysis/diag/n_answers.py`) holds the ten answers and the ten entry points.
GSM8K: the answer text alone, not the reasoning, with LaTeX's `{,}` read as a
comma; its numbers are the matches of `-?[\d,]*\.?\d+`, commas removed,
compared as numbers with the number after `####`. Two mechanical readings are
reported as bounds, and neither alone is called correct: strict, the last
number is the answer; lenient, the answer is among the numbers. A response
without answer text fails both. Every pair of arm and prompt at which the two
disagree is listed with the last 200 characters of its answer text. On Phase
I's responses the strict reading passes 8, 7 and 7 of 10 (no speculation,
depths 2 and 3) and the lenient one 10, 10 and 10: a right answer followed by
a check or a remark fails the strict reading, and differently by arm.
HumanEval: a fenced Python block opens with a line ` ```python ` and closes
with a line ` ``` `; a block never closed does not count, nor a fence without
the label. The code graded is the last such block of the answer text that
holds a `def` of the task's entry point, after the import lines of the task's
prompt; only if no block holds one, the last such block appended to the task's
prompt; then come the task's test and a call of its `check` on the entry
point; a response without such a block fails. The last block alone would not
do: in Phase I it defines the entry point in 4, 4 and 2 of 10 responses, the
others ending with an example or a test, while some block defines it in 10, 10
and 10. `gsm8k_strict`, `gsm8k_lenient` and `humaneval_code` in
`analysis/n_predictions.py` apply these rules. The code runs after the run,
never during it, one response at a time: in `unshare -r -n -m -p -f
--kill-child --mount-proc`, where `/` is remounted read-only (a bind remount),
`$HOME`, `/tmp`, `/dev/shm` and `/run/user/<uid>` are each covered by a
read-only empty tmpfs, the repository's path too if it still exists after
that, and the working directory is a writable tmpfs of 64 MiB; under limits,
set inside the namespace, of 2 GiB of address space, 64 processes and 16 MiB a
file written; the namespace's first process is killed at 10 s, and every
process in it dies with it. It passes when it exits with 0 in that time.

**Decision.** None. Later phases keep Qwen4's file and the #33778 build, with
MTP at depth 2 for one request at a time, as Phases M and I set them. Every
outcome below leaves the settings as they are, and the README reports it:

- Q1 and Q3 both showing Qwen4 faster, or both slower: the README says so of
  these two files on this host and build. Any other outcome: the README gives
  each verdict and states no comparison of the two models as a whole; a
  statement about both is made only when both agree.
- Q2 for Qwen4 not showing depth 2 faster, or choosing depth 3: the README
  reports it beside Phases M and I, as a result on another build; whether
  later phases move to this build or depth is a phase of its own.
- Q2 for Qwen3.6, either way: the README reports Qwen3.6's gains and setting.
- Q4, either way or not judged: the README reports it, as a statement about
  these files' MTP layers.
- An arm failing the crash rule: its comparisons are not judged, and the
  README names it with its crashes.
- The known negative failing or not judged: no other verdict; the build and
  harness are examined and the next step is a registered rerun.

**Predictions.** From `analysis/n_predictions.py`, a derivation and not
evidence; the numbered list below is printed there word for word. Qwen4's from
Phases M and I on the #33778 build: depth 2 over no speculation 1.4338 at 512
tokens and 1.4392 at 2,048, depth 3 1.4523 and 1.4550, and depth 2 over depth
3 0.9873 and 0.9892. The build changes, so each range is widened on each side
by the largest change one change has made here in that ratio: at depth 2
1.0348 and at depth 3 1.1157, Phase M's new head
(`analysis/m_report_m1_20261210_164550.md`), larger than #33778's 1.0116 at
depth 2 (`analysis/h_report_h1_20261209_021336.md`), and for depth 2 over
depth 3 the new head's 1.0782. Qwen3.6's gain at depth 2 from the qwen3.6
repository's five measurements: +22.7 % (README.md 158, run O2, Q8_0 head);
+22.1 % (v4_audit_2026_08_25/README.md 1170, run M1, Q8_0 head, three
repeats); +21.6 % (v4_audit_2026_08_25/README.md 1170, run Q, Q8_0 head, five
repeats); +26.6 % (v4_audit_2026_08_25/README.md 1171, run M4, Q4_K_M head,
three repeats); +27.0 % (v4_audit_2026_08_25/README.md 1171, run Q, Q4_K_M
head, five repeats). They are pooled decode rates, where this phase's verdicts
are per-prompt estimates, which at depth 2 on Qwen4 ran 1.0579 times the
pooled ratio in Phase I and 1.0293 in Phase M; the range's high end is moved
by the larger; its low end is left as it is, since that ratio was never
measured for Qwen3.6 and moving it would narrow the range. They ran on
Qwen3.6's UD-Q4_K_XL file with a head exported and quantised apart, at a power
limit of 350.00 W (each run's own `manifest.json` under
`v4_audit_2026_08_25/data`, runs M1, O2 and Q), on build 3737e4137, on the
same ten prompts (v4_audit_2026_08_25/README.md 1087; run Q's manifests give
its prompt set as v1, of 10) with every response cut at 300 tokens (README.md
40), on another host. The range is then widened on each side by the spread
that repository found in its DFlash at depth 2 measured twelve times in a day,
+17.3 % to +26.7 % (README.md 62), and still holds none of the other
differences: the host, the build, the file, the head's precision, the cap, the
prompts and the estimator beyond the shift above. It is a guess at the size,
wide on purpose. A direction or a setting is predicted only where the
stand-ins below make it at least 0.8 likely at both ends of its range. Nothing
has measured Qwen3.6 at depth 3 or either model without speculation on this
build, so Q1 and Q3 have no prediction.

1. The known negative holds: no arm's text for a prompt differs between blocks
   beyond the share allowed.
2. Q2, Qwen4: depths 2 and 3 are each more than 1 % faster than no
   speculation, depth 2 rounds to 1.39 to 1.49 and depth 3 to 1.30 to 1.62.
3. Qwen4's setting is not predicted: depth 2 over depth 3 rounds to 0.92 to
   1.07.
4. Q2, Qwen3.6: depth 2 is more than 1 % faster than no speculation, rounding
   to 1.13 to 1.45.
5. Q4, if both settings are depth 2: Qwen4's gain over Qwen3.6's rounds to
   0.95 to 1.32; its direction is not predicted.
6. Q1 and Q3: no direction is predicted, nor Qwen3.6's gain at depth 3 or its
   setting.

Prediction 1 is scored on the counts, whatever the families give. Any other
prediction is not scored when a comparison it uses is not judged or gives no
verdict, or when it involves an arm that fails the crash rule; a range is
scored on the point estimate rounded to two decimals, and a direction or a
setting on the verdict. With the stand-ins below, at the low and high ends of
each range, and with the standard error an interval uses drawn as the estimate
it is: Qwen4's depth 2 is more than 1 % faster with probability above 0.999
and above 0.999, depth 3 with above 0.999 and above 0.999, Qwen3.6's depth 2
with above 0.999 and above 0.999; Qwen4's setting is depth 2 with below 0.001
and above 0.999; and with both settings at depth 2 Qwen4's gain is shown
larger with below 0.001 and above 0.999.

**Size and precision.** No Qwen3.6 request has run on this host, so each
model's depth against its baseline takes Phase I's terms by prompt and block
for that depth on the new file, its choice Phase I's depth 2 against depth 3,
a comparison of the two models Phase I's depth 2 against no speculation (two
arms whose texts differ), and the difference of the gains two such contrasts
added as if independent. With 100 prompts and 6 blocks the half-widths are
2.18 % (Q1), 2.81 % and 4.07 % (Q2 at depths 2 and 3), 1.22 % (the choice,
two-sided at 95 %), 2.18 % (Q3) and 3.10 % (Q4); depth 2 is shown more than
2 % slower than depth 3 when its estimate is below about 0.9681. Two servers
with the same text, Phase I's known negative, give 0.10 %, a floor no
comparison of two models can go below.

**Cost.** From Phase I, on the #33778 build: an arm-run took 19.1 s beyond its
requests; a request without speculation took 6.11 s and 734 tokens on average,
an arm-run 10.5 min; at depth 2 4.59 s, 743 tokens and 8.0 min; at depth 3
4.65 s, 745 tokens and 8.1 min. Nothing has measured Qwen3.6's file here, so
its arms are bounded: low, as long as Qwen4's of the same setting; middle,
Qwen4's lengths at the qwen3.6 repository's lowest rate, 103.3 tok/s with
prompt processing included (v4_audit_2026_08_25/README.md 845), and at the MTP
depths that rate times the low end of Qwen3.6's range; high, every response to
2,048 tokens at those rates. The run takes 5.31 h low, 6.12 h middle and
11.98 h high. The high bound is past the 8 h aimed for, and holds only if
Qwen3.6 runs every response to the cap at the lowest rate its repository
measured, prompt processing included, on a larger file. The model file changes
19 times between consecutive arm-runs. The two models' files hold 50.2 GB
together and the host 31 GiB of memory, so the page cache cannot hold both,
and a server whose file the arm-run before did not load reads it from disk,
which adds to its start and is not in these figures. The build, the pilot,
crashes and retries add to it. No crash is planned for: Phases M and I had
none in 10,000 and 3,600 requests at stock clocks, but neither model has run
on this build here.

**Load pilot.** Before the run, `D_PILOT=load-n1`, with the offsets at 0,
starts each of the six arms once with the run's argv and request bodies, warms
it up and sends the first two prompts. A check then confirms what Phase I's
control confirmed (each server's commit, the libraries' sha256, the MTP arms'
logged `n_max`, `n_min`, `p_min` and `backend_sampling`, a baseline that
drafts nothing, peak memory at least 512 MiB under the 24,123 MiB CUDA
reports, stock clocks, and every streamed request read as Phase I's rules
require), and that each server's log names its arm's file and the architecture
of its header, each MTP server creates its draft context against its arm's
file, no Qwen3.6 server places a tensor by `-ot`, the prompt each server
renders for the first prompt (`/apply-template`) ends with the opening its
header's template gives, and each response carries reasoning text. And that
MTP works, not only drafts: over its two prompts each MTP arm accepts at least
0.5 times Qwen4's share of drafted tokens accepted over the same prompts in
Phase I at its depth, 0.256 at depth 2 and 0.203 at depth 3 (Qwen4's 0.513 and
0.406; the qwen3.6 repository's Qwen3.6 accepted 78.4 % at depth 2, README.md
158), and no Qwen3.6 server's log holds "QWEN MTP using d2t draft-vocab trim".
The pilot also records the Qwen4 server's resident memory and the host's
available memory. It keeps counts and the checks' outcomes, and each server's
time from its start to ready, not the timings of a request, so that nothing
from which a decode rate could be derived is kept. A failed check is a fault
of the harness, the build or the files: it is repaired and the pilot run
again. If either file does not load, an MTP server creates no draft context,
an MTP arm accepts less than that share, or a Qwen3.6 server trims its draft
vocabulary on this build, this phase does not run as registered: a dated
revision is registered before any Phase N data. The run accepts a pilot of its
own commit, or of an ancestor whose tree differs from the run's in this file
alone.

**What the harness must do.** Beyond what Phase I's harness does:

- Build 4897f076248f6198d9d1f0679f5c2219156f9aa8 with Phase H's build steps
  and checks, write `docs/builds/4897f0762-upstream.PROVENANCE.txt`, and check
  the binary's version line and every argv flag against it; the record's
  sha256 and the tree go into a dated addendum to this section before the
  pilot, which the driver reads.
- `D_RUN=n1` and `D_PILOT=load-n1` in `bench/run_d.sh`, the six arms in one
  6 x 6 Williams square, seed 20261225, the blocks checked against
  `analysis/n_predictions_output.md`'s; the prompt file's sha256, the hang and
  both files' forms (`` `path`, sha256 `hex`, N bytes ``) read from this
  section alone, from its `## Phase N:` heading to the next heading of its
  level, each exactly once or the run refused.
- Two model families in one run: a model suffix, `-qwen36`, for which the
  runner gives `-m` Qwen3.6's file and drops `-ot per_layer_token_embd=CPU`,
  beside `-mtp1207` for Qwen4's file; every other flag the same;
  `bench/d_argv_check.py --n1` and `analysis/d_report.py`'s `RUNS["n1"]`
  holding each arm's argv as "Arms" states it.
- Each file checked against its sha256 and size before a pilot or run
  (`bench/m_models.py`), Qwen4's two files as Phase K checks them, Qwen3.6's
  against this section's; a request refused whose server log does not name its
  arm's file and architecture, or whose MTP server's draft context names
  another file.
- For each streamed request, kept with its row and recorded as the stream is
  read, since the steps hold no channel: the client's receive time of the
  first answer chunk, as "Analysis" defines it, and of the last chunk with
  reasoning text, beside the steps it keeps already (whose first gives the
  first token's time; `bench/i_stream.py` reads each chunk's receive time and
  channel); the load pilot keeps none of them.
- The grading, after the run and apart from it, as "Analysis" states it,
  applying the rules of `analysis/n_predictions.py`: the pinned GSM8K and
  HumanEval files fetched once and checked against their sha256, each prompt's
  source line against its `source_line_sha256`; the grader's results kept
  beside the report. Its tests cover each rule: an answer with commas, with
  LaTeX's comma, a negative and a decimal number, an answer followed by a
  check, a number in the reasoning alone, no answer text; a solution followed
  by a usage block, a doctest in a block without the label, a block never
  closed, no block, and no block with the entry point's `def`; and the
  sandbox: writes to `$HOME` and to `/tmp` fail, a read of the repository
  fails, a fork bomb is stopped within 64 processes, an ordinary child can be
  created, a connection fails, and a child that calls `setsid` does not
  survive the time limit.
- In the sandbox: the writable working tmpfs is mounted on a directory that
  exists before `/tmp` is covered, such as `/mnt`, or on one created before
  then; the code under test is passed in on the interpreter's command line or
  its standard input (`python3 -I`), since no file outside the sandbox can be
  read; and the test that no process survives the time limit finds processes
  by the PID namespace or by a pid file, never by command line.
- The load pilot's checks above, the rendered prompts read with
  `/apply-template`.
- The report, `analysis/n_report.py`, with the families, rules, decision,
  predictions and the described figures, the pooled ratios beside the
  per-prompt ones, applying `choose` and the other rules of
  `analysis/n_predictions.py` as they stand there, which reproduces its output
  byte for byte from the run's directory.
- Tests that loop over all six arms, and each new guard with a mutation in
  `tests/mutate.py` that the suite kills.

**Not in this phase.** Qwen3.6's file without an MTP layer, or any other
quantisation; depths other than 2 and 3; DFlash and external draft models; the
#33778 build; thinking off; requests in flight; long prompts; responses past
2,048 tokens; the power limit; the clock offsets; the quality of the text
beyond the described grading.

### 2026-12-15: a step's tokens and cost, described, and three upstream issues

Written after this section was merged and before any Phase N data: no Phase N
load pilot or run has started, and this repository tracks no `results/n1_*` or
`results/pilot/nload_*` directory. It adds one described quantity and the
upstream context a reader needs. No verdict, level, arm, schedule, rule or
prediction above changes.

**A step's tokens and its cost (described, not judged).** For each model and
depth, over the arm's counted requests of kept prompts: the mean tokens a
verification step, the sum over requests of `predicted_n` less one over the
sum of `log_draft_calls`; and the cost of a step, the sum of `predicted_ms`
over the sum of `log_draft_calls`, divided by the same model's time per token
without speculation, the sum of `predicted_ms` over the sum of `predicted_n`
of its baseline arm. `log_draft_calls` is the count of draft calls the runner
already reads for each request from the statistics line of its server's log
(`log_request_counts` in `bench/retest_runner.py`); `log_accept_calls`, the
calls whose draft was not empty, is reported beside it. A step is counted
there, not derived from `predicted_n` and `draft_n_accepted`. The two counts
are close and not the same: in Phase I's 3,000 MTP requests the logged draft
calls equal `predicted_n` less one less `draft_n_accepted` in 1,998 and differ
from it by one in the others, with how the response ended. The first token of
a response comes from the prompt's pass and belongs to no step. The first
figure over the second is the arm's pooled ratio to no speculation, up to that
first token, so a difference between the two models' MTP gains can be read as
a difference in tokens a step, which acceptance sets, and in the cost of a
step. This is the relation the author's Qwen3.8 study used, the speed-up as
the mean tokens a step over the step's cost (`docs/COST_MODEL.md` and section
4 of `docs/UPSTREAM_CONTRIBUTIONS.md` in
thc1006/qwen3.8-speculative-decoding-rtx3090, at commit 705dc2242). If this
build's log does not give the counts for a request, the two figures are not
reported for its arm and the report says so. No verdict rests on them, and Q4
is read as registered.

**Upstream issues.** In ggml-org/llama.cpp, each read with `gh api` on
2026-12-15:

- #25618, open since 2026-07-13: under greedy sampling the output with
  speculative decoding differs from the output without it on quantised
  targets. A maintainer's comment of 2026-10-27 there puts the cause on CUDA
  at the target running different kernels for one token than for a
  verification batch of several. "At temperature 0 MTP changes the text" in
  "Analysis" is this known behaviour.
- #34210, open since 2026-12-09, with pull request #34213 open and not merged,
  so not in build 4897f076: with `draft-mtp` a request's output depends on
  whether its server has already served a request, because a hidden row kept
  for the next draft is not reset; its reporter found every later output the
  same whatever ran between. In `bench/retest_runner.py` every server started
  for an arm-run, one started again after a crash included, answers a warm-up
  request before any measured request, which is what "after a warm-up" in
  "Prompts and requests" means; each server's record holds the warm-up's
  outcome, and all 36 servers of Phase I's square recorded it as answered. So
  every measured request of Phase N, in the square or in a retry round, goes
  to a server that has served a request, and the known negative and the
  described comparisons of texts are made within that state. Nothing here
  measures a server's first request.
- #33673, open since 2026-12-04: an illegal memory access under CUDA with
  `draft-mtp` at depth 2 or more on qwen4exp, reported with two slots and, in
  its comments, by others with one. Phase N runs one request at a time at
  depths 2 and 3. A crash is handled by the registered crash rule and reported
  with this reference. Phase K ran 8,000 requests on the #33778 build at stock
  clocks, 4,000 of them at depths 2 and 3, without a crash.

### 2026-12-15: the build's record

Written before any Phase N data, as "What the harness must do" asks: no Phase
N load pilot or run has started. The build at the registered commit was made
with Phase H's build steps and checks in a clone of its own, and its record is
`docs/builds/4897f0762-upstream.PROVENANCE.txt`
(sha256 2674f0d7b44dbaf58757d7f196173618cb3c27bed2e227acb30935f27f4196cf);
the build's tree is `84301b517f7b03da49a688e79d21281444578d5e`. The driver
reads both from here, each exactly once. No verdict, level, arm, schedule,
rule or prediction above changes.

### 2026-12-15: the grader's sandbox

Written before any Phase N data: no Phase N load pilot or run has started,
and the grader runs only after the run. No verdict, level, arm, schedule or
prediction above changes, and no rule but the grading's sandbox and its pass
rule, which follow.

A review of the harness found that the registered sandbox let code under test
out in three ways. A program that cancels its parent-death signal outlived
the kill of `unshare`, since it was the namespace's first process. The
read-only remount of `/` did not reach separate mounts (`/run/lock`,
`/dev/mqueue`), the host's sockets under `/run` stayed reachable, and the
namespace shared the host's System V IPC. And a sandbox that failed to start
was graded as the program's failure.

The sandbox is now `unshare -r -n -m -p -i -f --kill-child --mount-proc sh -c
<script>`, with `-i` for an IPC namespace of its own. The script stays the
namespace's first process, with the interpreter as its child: it remounts
every mount read-only, keeping each mount's own flags, then mounts the working
tmpfs on `/mnt` and covers `$HOME`, `/tmp`, `/dev/shm`, `/dev/mqueue` and the
whole of `/run` each with a read-only empty tmpfs. At the time limit the
namespace's first process is killed, and the grader confirms that no process
of the PID namespace remains. A sandbox that does not report its setup
complete, which it does once the limits are in force and just before the
interpreter starts, or leaves a process behind stops the grading with no
grades written; the grades are written to a temporary file renamed only once
every response is graded. The grader reads the program's standard output and
error as they come and keeps the last 64 KiB of each, so a program that floods
its output cannot fill the grader's memory. The limits are unchanged.

A program passes when it exits with 0 within the time limit and its last line
of output is a value the grader generates for it, printed after `check` on
the entry point returns. A program that exits with 0 before its check runs,
as `sys.exit(0)` or `unittest.main()` under `if __name__ == "__main__":` do,
does not pass. The value is a constant in the program's own text, which the
code under test can read: it stops a program that exits early by accident, not
one written to pass without its check.

### Phase N results, 2026-12-16

Run `results/n1_20261216_103002`, on main at e53d2cd, after the load pilot
`results/pilot/nload_20261215_215608` on the same commit, which the driver's
control accepted (`n_control_check.txt`). The driver wrote env.txt at 11:25:30
on 2026-12-16 and `RUN_COMPLETE` at 17:10:45; its chain started it at
10:30:02. Report: `analysis/n_report_n1_20261216_103002.md`
(`analysis/n_report.py`, which reproduces it byte for byte from the run's
directory). The note under its title, that the runner that ran is not
byte-identical to bench/retest_runner.py in this tree, refers, as of
2026-12-23, to PR #66, PR #68 and PR #73, merged after the run: PR #66, which
changed how the runner stops servers; PR #68, which added Phase P's arm-runs
to it; PR #73, which changed how it starts and stops servers; the run's
manifest records the sha256 of bench/retest_runner.py at e53d2cd. Grades: the
run's `n_grade.json` (`analysis/n_grade.py`, after the run). The run gives
verdicts.

Three pilot chains ran before it. The first, on 303fdc8 from 18:26:33 on
2026-12-15, wrote `results/pilot/nload_20261215_182733`, which passed its
control; its `kernel.log` holds 3 NVRM lines, each a `NV_ERR_NO_MEMORY`
failure. At the time about 14 GB of agents' copies of the repository were in
the scratch directory, a tmpfs held in the host's memory. The second, on the
same commit, stopped at the driver's preflight before any request: a test of
the runner's suite failed because the first pilot's directory existed in the
working tree (fixed in PR #60). The third, on the run's commit, wrote
`results/pilot/nload_20261215_215608`, the pilot the run names; its
`kernel.log` holds 0 NVRM lines. The copies had been removed before the second
chain: it, the third and the run's chain logged `/tmp`, which holds the
scratch directory, with 498, 499 and 499 MiB in use when they started. The
third pilot, the next to send requests after the removal, logged no NVRM line;
no other test of the cause was made. The first pilot is kept as the record of
those lines. The chain scripts and their logs are in
`results/chain_n_20261215`.

**Requests and crashes.** 3,600 of 3,600 requests counted: six arms, six
blocks, 100 prompts, each at its first attempt, so both retry rounds had
nothing to send, and no prompt was left out by the 32-token or ending rule. No
server crashed and nothing hung: no P, D or O crash in any arm, and
`kernel.log` holds no Xid line. The crash rule finds none of the four MTP arms
failing (each 0 own crashes against its own baseline's 0).

**Known negative.** It holds: of the 600 pairs of arm and prompt, each judged
on its six blocks, none had a text, reasoning or answer that differed between
blocks.

**Q1.** Qwen4 without speculation against Qwen3.6 without speculation: 0.7583
(0.7567 to 0.7599), 95 %: Qwen4's file is slower.

**Q2** (98.75 %). Against its own model's no speculation: Qwen3.6 at depth 2
1.5361 (1.5117 to 1.5609), at depth 3 1.5638 (1.5249 to 1.6037); Qwen4 at
depth 2 1.4631 (1.4235 to 1.5040), at depth 3 1.4595 (1.4021 to 1.5193). Every
depth is faster and eligible. Depth 2 over depth 3, its upper bound one-sided
97.5 %: Qwen3.6 0.9823 (0.9738 to 0.9908), Qwen4 1.0025 (0.9896 to 1.0155);
neither is shown more than 2 % slower, so by Phase A's rule both settings are
depth 2.

**Q3.** Qwen4 at depth 2 against Qwen3.6 at depth 2: 0.7223 (0.7124 to
0.7323), 95 %: Qwen4's file is slower. With Q1 that reads, as registered, as
Qwen4's file slower than Qwen3.6's both without speculation and at their
settings, on this host and build. The settings were chosen on this run's data,
which favours the arm chosen; Q3 is read with that in mind.

**Q4.** Qwen4's gain at depth 2 over Qwen3.6's: 0.9525 (0.9399 to 0.9653),
95 %: Qwen4's gain is smaller. It compares these two files' MTP layers, which
unsloth quantised differently, not the two models' heads at equal precision.
The two gains are over responses of different lengths, and a response's first
token belongs to no step, so it weighs more in a short response's rate than in
a long one's.

**What Q1 and Q3 compare.** Each is a decode rate over each model's own
responses, which differ in text and length. Median response length: 1,246,
1,268 and 1,436 tokens for Qwen3.6 without speculation and at depths 2 and 3,
624, 639 and 590 for Qwen4; 156, 144 and 162 of each Qwen3.6 arm's 600
responses reached 2,048 tokens, 36, 54 and 42 of Qwen4's. Over the first k
tokens of both responses, k the fewer either generated (described): Q1 0.7565,
Q3 0.7178, the same direction. Qwen3.6's file decodes each token faster here,
and its responses are longer. Of each arm's 600 responses, Qwen3.6's had no
answer chunk in 90, 72 and 78, Qwen4's in 18, 24 and 12. No end-to-end time is
judged. The two files spend their bits differently: routed experts 3.78 bits
per weight in Qwen3.6's file and 4.33 in Qwen4's, attention and linear
attention 8.59 and 6.85, the MTP layer 4.02 and 5.53; Q1 and Q3 are statements
about these files, not about the two models at equal quantisation.

**Predictions.** 1, the known negative holds: correct. 2, Qwen4's depths 2 and
3 more than 1 % faster and in their ranges: correct. 3, Qwen4's depth 2 over
depth 3 in its range: correct (1.0025). 4, Qwen3.6's depth 2 rounding to 1.13
to 1.45: wrong, 1.5361 rounds to 1.54; it is more than 1 % faster, as
predicted. 5, Q4 with both settings at depth 2 rounding to 0.95 to 1.32:
correct, 0.9525 rounds to 0.95, the range's low end, which every estimate from
0.945 up reaches: near the edge. 6: nothing to score.

**Described, not judged.** Pooled beside per prompt, each arm's tokens over
its decode time summed: Q1 0.7547 (per prompt 0.7583), Qwen3.6's depth 2
1.5101 (1.5361), Qwen4's depth 2 1.3854 (1.4631), Q3 0.6923 (0.7223). The same
text as without speculation in every block: Qwen3.6 at depths 2 and 3 in 4 and
3 of 100 prompts, Qwen4 in 5 and 5. Drafted tokens accepted: Qwen3.6 0.7721
and 0.6775, Qwen4 0.6040 and 0.5009; tokens a verification step (the first
addendum): Qwen3.6 2.5438 and 3.0320, Qwen4 2.2072 and 2.5018, a step costing
1.6859, 1.9957, 1.5954 and 1.8600 times its model's time per token without
speculation.

**The grades.** HumanEval: Qwen3.6 passed 6, 6 and 12 of 60 without
speculation and at depths 2 and 3, Qwen4 60, 60 and 60. Every one of Qwen3.6's
54, 54 and 48 failures is a response cut at the cap of 2,048 tokens with no
answer text, so the grader found no Python block: it is the cap, not code
written wrong. Of the 60 code responses, 54, 54 and 54 of Qwen3.6's reached
the cap, 0, 0 and 6 of Qwen4's, and every one of Qwen4's passed. GSM8K,
strict: Qwen3.6 60, 60 and 48 of 60, Qwen4 48, 48 and 36; lenient: Qwen3.6 60,
60 and 48, Qwen4 60, 60 and 60. Qwen3.6's 12 misses at depth 3 are responses
cut at the cap with no answer text.

**The power cap.** Decode samples with the software power cap among the card's
clock event reasons: Qwen3.6's MTP arms 2,952 of 2,967 and 3,114 of 3,115, its
baseline 91 of 4,664; Qwen4's arms 81 of 3,626, 151 of 2,579 and 872 of 2,712.
Described; what it does to the rates is not measured.

**Against Phase I.** Each Qwen4 arm's rate against Phase I's arm of the same
depth, per prompt, a change of build and session together (described): 1.0319
without speculation, 1.0491 at depth 2, 1.0351 at depth 3.

**Decision.** None, as registered: every outcome leaves later phases' settings
as they are.

### Erratum to Phase N's build record, 2026-12-17

Line 2 of `docs/builds/4897f0762-upstream.PROVENANCE.txt` names the local path
of the script that wrote the record, `n_provenance.sh`, a script in a
temporary scratch directory and not in the repository. The path says where
that script was when it ran; it is unrelated to the build's content, and the
record's other lines, from the commands' output, do not depend on it. The file
stays as it is: the dated addendum to this section gives its sha256, and the
driver checked the file against it before the load pilot and the run, so a
changed byte would no longer be the record they checked.

## Phase P: thinking off, and requests in flight, on Phase N's build

Registered 2026-12-17, after Phase N's results and before any Phase P data: no
Phase P run, smoke test or pilot had taken place when this was first
committed, and no server of this build had run with more than one slot or with
thinking off on this host. The harness is written after this text; what it
must do is listed under "What the harness must do". Every planning figure
below is printed by `analysis/p_predictions.py`, whose output is
`analysis/p_predictions_output.md`, and `python3 analysis/p_predictions.py
--section` prints this section whole. The row length and type of every tensor
of Qwen4's new file are read from its GGUF headers by
`analysis/diag/p_rows.py`, whose record is `docs/weights/p_rows.json`. Any
later revision is listed at the end of this section with what had run by then.

**Why.** Every phase so far but D2 and D3, which ran the old file on an older
build, ran Qwen4 with thinking on and one request at a time. Phase N measured
the new file's MTP gain at depth 2 on build 4897f076 one request at a time.
This phase asks what that gain becomes with thinking off, and with two and
four requests in flight.

**Questions.** On Phase N's build, file and argv, at stock clocks and 420 W,
on Phase H's 100 prompts with responses of up to 2,048 tokens, streamed:

1. T1: MTP at depth 2 against no speculation with thinking off, one request at
   a time: thinking off's gain.
2. T2: the same with thinking on, Phase N's comparison in a new session.
3. T3: T1's ratio over T2's, whether MTP gains more or less when the model
   answers without reasoning first.
4. F1 and F2: MTP at depth 2 against no speculation in the aggregate rate with
   two and with four requests in flight.
5. F3 and F4: F1's and F2's ratio over the same ratio at one request in
   flight.

None of the answers changes a setting of later phases (Decision).

**The build, the file and the server.** Phase N's: upstream llama.cpp at
4897f076248f6198d9d1f0679f5c2219156f9aa8, its build record and checks as Phase
N's section and its addendum give them, and Qwen4's new file, the two files
Phase N's section names with their sha256 and sizes. Every arm runs Phase N's
argv for its Qwen4 arm of the same speculation (no speculation, or depth 2),
with `-c 16384` and `--parallel 1` at one request in flight. An arm at N in
flight adds `--parallel N -cb` and runs `-c 16384N`, so every slot keeps
16,384 tokens, D3's form. No arm passes `-kvu` or `--kv-unified-per-slot`:
with an explicit `--parallel` this build keeps a separate cache for each slot
(`common/common.h` 607, `tools/server/server.cpp` 154).

**Arms.** Eight, in one invocation of the driver:

- `baseline-u4897f07-mtp1207` and `spec-mtpe-n2-u4897f07-mtp1207`: Phase N's
  two Qwen4 arms, one request in flight, thinking on.
- `baseline-u4897f07-mtp1207-think0` and
  `spec-mtpe-n2-u4897f07-mtp1207-think0`: the same servers, thinking off.
- `baseline-u4897f07-mtp1207-c2` and `spec-mtpe-n2-u4897f07-mtp1207-c2`: two
  requests in flight, thinking on.
- `baseline-u4897f07-mtp1207-c4` and `spec-mtpe-n2-u4897f07-mtp1207-c4`: four
  requests in flight, thinking on.

Each arm-run starts its own server. Thinking is set per request, but an
arm-run is one treatment, so no server serves both states.

**Thinking off.** Each request of a `-think0` arm carries
`chat_template_kwargs {"enable_thinking": false}` (D2's method); the other
arms carry no template variable, as in Phase N. Whether it took effect is read
from each response's reasoning text, never from the prompt: a thinking-off
request that returns reasoning text is left out with its prompt (Rules), and a
thinking-on request with none is listed.

**Requests in flight.** Every arm-run sends all 100 prompts once, in the
file's order, from one queue that N client workers draw from; a worker sends
its next request when its last one has ended. Worker w names slot w in every
request (`"id_slot": w`), its id set once per thread by the pool's
initializer, so the record holds each request's slot. The server log's
per-slot `processing task` lines must agree with the records' counts per slot.
The warm-up is N requests at once, one a slot, so every slot has served a
request before the measured ones. An arm-run whose client never had N requests
in flight is refused. A request whose first streamed token comes later than 3
times its level's median is listed.

**What this build does with more than one slot.** Speculation stays on: one
MTP context serves every slot (`tools/server/server-context.cpp` 1540-1543,
1568-1575). Each slot drafts for itself, but every drafting slot's step is
decoded in one batch (`common/speculative.cpp` 2275 onwards), the target
verifies every slot's tokens in one batch, and acceptance and rollback are per
slot. After every target decode the server passes the whole batch, all slots'
tokens, to the MTP context (`tools/server/server-context.cpp` 4758-4761), and
`process()` runs it as one batch with no outputs. Upstream issues read on
2026-12-17: #33673 (open since 2026-12-04), an illegal memory access under
CUDA with MTP at depth 2 or more on this architecture, first reported with two
slots, later with one, reproduced on a host with an RTX 3090 among its cards,
with no fix merged; #34920 (open since 2026-12-16), Qwen4 collapsing into a
repeated character under `-np 4 -kvu` once prompts pass one ubatch, at a
commit this build holds; #30368 (open since 2026-10-12), MTP with
`--kv-unified` and more than one slot failing on Metal; #34922 (open since
2026-12-16), one slot's decode stalling while another prefills a long prompt.
Of Phase H's prompts 5 pass 512 tokens on Qwen4 (Phase N: 36 to 774).

**Schedule.** One 8 x 8 Williams square, eight blocks: the runner's rows over
the arms in the order listed above (`bench/retest_runner.py`,
`williams_square`), shuffled with Python's `random.Random(20261228)`, a seed
no earlier phase or draft uses. `analysis/p_predictions_output.md` lists the
blocks. The square balances position and first-order carryover over all eight
arms, between levels too, which F3 and F4, contrasts within blocks, need. If
the time estimate's low end (Cost) were past 8 h the phase would run six
blocks of the square; it is not, so it runs eight.

**Rules.** Phase N's "Rules", with Phase I's retry rounds, crash classes P, D
and O and crash rule, apply, each MTP arm tested against its own baseline at
the same level and thinking state, with these changes:

- The runner resends a request on a new server one request at a time, so with
  an arm at two or four in flight in the run no request is resumed, at any
  level: a crashed arm-run is run again whole, in the retry rounds, as in D3.
  A retried arm-run is compared with its own block's baseline at the same
  level, and the report lists every retried block. At two and four in flight a
  `Drafts may degrade` line, which names no task, makes the arm-run not count;
  it is listed and run again in the retry rounds like a crashed one, and the
  report gives the number of such arm-runs per arm.
- At two and four in flight a crash is one event per server instance, however
  many requests it ends, and its exposure is the prompt tokens of every
  request sent in that attempt. It is classed by the server instance: O if any
  Xid other than a lone 109 appears, or a CUDA error line, with or without a
  lone Xid 109, or any other fault Phase I's class O lists (an abort or signal
  without an Xid, an HTTP error from a live server, a server not ready within
  300 s with no Xid 109); otherwise, with a lone Xid 109, P if any request in
  flight at the crash lacks its `n - 4` line or none is in flight, and D if
  there are requests in flight and every one has it. A request is in flight
  when the server log shows its task launched and not finished: a warm-up
  request is one, and a request the client has sent that the log does not show
  is not. With none in flight, as at startup before any warm-up, the crash is
  P, as Phase I's runner classed every crash before a measured request: it
  read the `n - 4` line only for measured requests. Here a warm-up request in
  flight is classed by its own `n - 4` line, so a crash during the warm-up can
  be D, where Phase I's runner would have made it P; its prompt tokens add
  nothing to the exposure, as in Phase I. A kernel log that cannot be read at
  a crash makes it O, and the report flags the crash; it is left out of a
  baseline's count, as in Phase I. Here a CUDA error line beside a lone Xid
  109 is O, where Phase I would class it P or D, since at two and four in
  flight it cannot be tied to one request. P counts against no arm, D and O
  against the arm, as in Phase I. A crash with #33673's signature is reported
  with that reference.
- A request unanswered within 120 s while its server lives is a hang, the same
  rule as Phase I's.
- A prompt is left out of every comparison of family T if any counted request
  for it fails Phase A's 32-token or ending rule (Phase N's rule), or if a
  thinking-off request for it returns reasoning text. Each comparison needs,
  for each prompt kept, 5 of the 8 blocks in which every request it uses
  counted; with more than 10 of the 100 prompts left out for any of these
  reasons or short of blocks, it is not judged. Family F counts every request
  and leaves none out; F1 and F2 are judged only with at least 4 blocks
  counted for both arms, F3 and F4 only with 4 blocks common to their arms and
  every arm judged.
- An arm failing the crash rule is not judged, nor any comparison that uses
  it.

No verdict is computed from a run that Phase N's rules would refuse, read with
this section's arms; and none but the known negative's when the known negative
fails or is not judged.

**Collapse.** There is no known negative at two and four in flight, and a
collapse, a response repeating itself to the cap with acceptance near 1,
raises MTP's rate. A response collapses when, in its last 512 tokens, a unit
of 1 to 16 characters repeats without a break over at least 256 characters, or
when it accepted at least 0.95 of at least 256 drafted tokens. The records
keep no token text, so the last 512 tokens are the last `len(text) x 512 /
predicted_n` characters of the reasoning and the answer joined. The thresholds
are fixed against Qwen4's 1,800 responses in Phase N, where neither rule fires
(highest acceptance over that many drafted tokens 0.9048 at depth 2 and 0.8671
at depth 3). In Qwen3.6's both fire, each on one prompt in all six blocks: the
repeat rule on its baseline at `dolly10920_general_qa`, a greedy loop without
speculation, and the acceptance rule at depth 2 on
`dolly14035_information_extraction` (0.9679), an answer that copies the
prompt. A collapse at two or four in flight is the model's own loop, listed
and not counted, only if the same prompt also collapses in the same way in the
1-in-flight thinking-on responses (`baseline-u4897f07-mtp1207` or
`spec-mtpe-n2-u4897f07-mtp1207`) in at least one block: the same rule, and for
the repeat rule a unit equal up to rotation (one is a cyclic shift of the
other); for the acceptance rule only `spec-mtpe-n2-u4897f07-mtp1207` can
supply the evidence, since a baseline drafts nothing. One that appears in the
baseline at the same level but not at one in flight counts. Every collapse in
an MTP arm is listed with its arm-run, and F1 to F4 are given with and without
the arm-runs that hold a counted one; an F is judged only if no counted
collapse occurred in its MTP arm.

**Analysis.** Families, Bonferroni within each, none across them:

- **Known negative:** Phase N's, over the four arms at one request in flight:
  a pair of arm and prompt is judged with at least 5 blocks in which its
  request counted and differs when its texts are not all the same; it holds
  when at most 1 % of the judged pairs differ, and is not judged when more
  than 10 prompts of an arm are not. At two and four in flight a request's
  batch partners change between blocks, so the text need not repeat: the share
  of prompts whose text is the same in every block, and the same as the arm's
  at one in flight, is described.
- **T** (98.33 %, three comparisons): T1, T2 and T3 by Phase H's estimator, as
  Phase N: each request's decode rate `predicted_n / predicted_ms`, the log
  ratio of two arms' requests for a prompt in one block, averaged over blocks
  and then over prompts, with Phase A's prompt and block terms; T3 per prompt
  and block over the blocks in which all four requests counted. Faster,
  slower, or not shown.
- **F** (98.75 %, four comparisons): the arm-run is the unit, since requests
  in flight share verification batches. Its measure is D3's rate while the
  server is full (`analysis/d_report.py`, `full_load_window`): tokens from the
  first request sent until the queue is empty and the first worker goes idle,
  over that time, a request still running then counted as if its tokens came
  evenly over its decode time. For each block, the log ratio of MTP's rate to
  no speculation's at the same level; the mean over blocks with a t-interval
  on blocks - 1 degrees of freedom, which holds for these 100 prompts. F3 and
  F4 divide by the same ratio at one in flight, read as the whole arm-run's
  rate, prompt processing and the gaps between requests included (D3's
  choice), whose window is the arm-run. That time is unmasked at one in flight
  and partly masked at two and four, which moves F3 and F4 toward 1: in Phase
  N MTP's gain over decode time was 1.3854 and over the whole arm-run 1.3711,
  a factor of 1.010.
- **Thinking off against thinking on**, the rates themselves: described, not
  judged. The two generate different text of different length, and a decode
  rate falls with context length, so a verdict would be about length.
  Described: the no-speculation rates off over on, per prompt and over the
  first k tokens of both responses (k the fewer, Phase N's reading); the
  lengths; the time to the first answer chunk with thinking on against the
  whole time with thinking off.

Described, not judged: each request's own decode rate at two and four in
flight, per prompt and pooled, a rate that depends on its batch partners,
which the queue order sets (the file's last 7 prompts are HumanEval's, so the
last requests of every arm-run share batches mostly with code prompts); per
arm-run, the window's share of the arm-run's time, the tokens interpolated at
its end and the queue order that ran; the whole arm-run's rate, tail included;
acceptance by draft position, tokens a step and step cost; requests per slot;
peak memory; clocks and power in decode windows; crashes by arm, class and
server instance with their exposure; every Xid line; and Phase N's grading of
GSM8K and HumanEval for all eight arms, each MTP arm's passes at two and four
in flight beside its baseline's at the same level.

**Where the kernels change.** Read in the build at 4897f076. An expert product
leaves MMVQ above 8 tokens for every type this file's experts use (`mmvq.cuh`
3, `mmvq.cu` 193-204, `mmq-few.cu` 1665-1666). A dense product with rows of
2,048 values or more goes to the few-row MMQ from a width of its type
(`mmq-few.cu` 1632 and 1668-1677, `mm.cu` 465, 498): Q3_K from 3, Q5_K from 3,
IQ4_NL from 4, Q4_K from 4, Q6_K from 4, IQ3_S from 5, Q8_0 from 5 and IQ4_XS
from 6. In `docs/weights/p_rows.json` (912 tensors over both files) the dense
products that qualify are 10 Q5_K in the MTP layer, 30 Q5_K in the main
layers, 1 Q6_K in the main layers and 261 Q8_0 in the main layers. A
verification batch carries 3 tokens a sequence, the catch-up as many, a draft
step one row a sequence; the catch-up computes the MTP layer before the output
selection, so not `nextn.hc_head_down` or `output.weight` (`qwen4exp.cpp`
675-687). What leaves MMVQ: no speculation at 1, target nothing; no
speculation at 2, target nothing; no speculation at 4, target 30 Q5_K and 1
Q6_K; MTP at 1, target 30 Q5_K, catch-up 9 Q5_K, draft nothing; MTP at 2,
target 30 Q5_K, 1 Q6_K and 261 Q8_0, catch-up 9 Q5_K, draft nothing; MTP at 4,
target 30 Q5_K, 1 Q6_K, 261 Q8_0 and 120 expert tensors, catch-up 9 Q5_K and 3
expert tensors, draft 10 Q5_K and 1 Q6_K. So the baseline at four and MTP at
every level change kernels for some products, and F1 to F4 each compare arms
whose kernels differ in different products; described, not tested.

**Decision.** None. The README's settings for thinking off and requests in
flight, the old file at depth 1, stand; this phase does not run the old file.
The README reports each verdict as a statement about the new file at depth 2
on this build.

**Predictions.** From `analysis/p_predictions.py`, a derivation and not
evidence; the numbered list below is printed there word for word. Prediction
2's range is Phase N's estimate, 1.4631, times exp(+/- z sqrt(2) se_N) at
95 %, with se_N 0.01081 from Phase N's records: 1.4199 to 1.5077. Phase N's
interval is not used as the range: it is wide for the prompt term, which this
phase shares with Phase N, and says nothing of a session effect. Of se_N
squared the prompts are 99.2 %, so a replication's own error is about 0.13 %;
sqrt(2) se_N, 1.5 %, is an allowance for the session and its context. Phases A
and A2, one build, file and prompts, gave gains within 0.001 of each other at
every depth; Phase I against Phase N, a build change in it, moved depth 2's
gain by 1.0167. The allowance is kept because this square, with arms in flight
and thinking off between Phase N's two arms, is not Phase N's. Predictions 3
and 5 to 7 are directions from D2 and D3, which ran the old file on another
build; D3's numbers enter no prediction. With eight blocks at 98.75 %, a
"faster" verdict at two or four in flight comes with probability 0.8 at a true
gain of 1.006 if the per-block spread is D3's (0.39 %) and of 1.060 if it is
qwen3.6's at four in flight (3.8 %); at that spread prediction 5 holds only
above a gain of 1.060. The output lists the probabilities at gains from 1.01
to 1.20.

1. The known negative holds for the four 1-in-flight arms.
2. T2: depth 2 is faster than no speculation with thinking on, and its
   estimate rounds to 1.42 to 1.51.
3. T1: depth 2 is faster than no speculation with thinking off.
4. T3: no direction is predicted.
5. F1 and F2: depth 2 is faster than no speculation at two and at four in
   flight.
6. F4: the gain at four in flight is below the gain at one (its interval below
   1).
7. F3: the gain at two in flight is below the gain at one (its interval below
   1).

Prediction 1 is scored on the counts, whatever the families give. Any other
prediction is not scored when a comparison it uses is not judged or gives no
verdict, or when it involves an arm that fails the crash rule; prediction 2's
range is scored as in Phase N, on the point estimate rounded half up to two
decimals, and a direction on the verdict.

**Size and precision.** Family F's half-width on the log scale is 1.18 times
the per-block SD of the log ratio (t 3.335, 7 degrees of freedom; 3.810 at 5):
0.46 % at D3's spread, 4.5 % at qwen3.6's, and 2.4 % at the 2 % assumed for an
interaction, as D3 assumed. Of family T, T2 is Phase N's comparison on the
same prompts, whose half-width that section gives; T1 and T3 have none from
Phase N, which ran no arm with thinking off.

**Cost.** From Phase N's Qwen4 arms: an arm-run's requests took 10.3 min
without speculation and 7.4 min at depth 2, and 17.7 s passed between one
arm-run's last answer and the next one's first request. With thinking off the
100 responses are bounded by Phase N's answers (388 tokens on average,
estimated by their share of answer characters) and its whole responses (759),
at its 123.5 tok/s: 5.2 to 10.2 min, and at depth 2 that over its gain of
1.372, 3.8 to 7.5 min. At two and four in flight the rate is Phase N's times
D3's aggregate factor without speculation, 1.49 at two (the geometric midpoint
of 1 and 2.21, two lying midway between one and four on a log scale) and 2.21
at four, plus a tail of 0.5 of a 2,048-token response at the level's rate a
stream: 7.1 and 4.9 min; at depth 2 these over assumed gains of 1.25 and 1.17,
5.7 and 4.2 min. D3's numbers enter this estimate only. A block takes 50.8 to
59.5 min and the run 6.8 to 7.9 h; six blocks would take 5.1 to 6.0 h. The
high end takes thinking-off responses as long as thinking-on ones. The build's
checks, the pilot, crashes and retries add to it.

**Load pilot.** Before the run, `D_PILOT=load-p1`, with the offsets at 0,
starts each of the eight arms once with the run's argv and request bodies,
warms it up and sends the first two prompts, and each MTP arm at two and four
in flight 20 further prompts, those with the longest responses in Phase N,
sent for crashes only. A check then confirms Phase N's pilot checks for every
arm, except that each `-think0` arm's first prompt, rendered with the template
variable (`/apply-template`), ends with an empty think block and its responses
carry no reasoning text, in place of Phase N's opening and reasoning checks;
and the acceptance check holds each MTP arm, the `-think0` and the in-flight
arms too, over its first two prompts to Phase N's floor at depth 2: at least
0.256, 0.5 times Qwen4's 0.513 over the same prompts in Phase I. It also
confirms that each arm at N in flight logs N slots of 16,384 tokens and no
unified cache, that its client reached N requests in flight over its pilot
requests after the warm-up, the further prompts included where the arm sends
them (over the warm-up only for an arm that sends none), that its slots'
counts match the log, that the kernel log can be read, that no response
collapses but by Collapse's exemption (the same prompt collapsing in the same
way in the 1-in-flight thinking-on responses of the pilot or of Phase N, whose
arms these are), and that peak memory stays at least 512 MiB under the
24,123 MiB CUDA reports. It keeps counts and the checks' outcomes, not the
timings of a request. 20 requests without a crash rule out, at 95 %, only a
per-request crash rate above 0.139, so a clean pilot does not show #33673
absent. A failed check is a fault of the harness: it is repaired and the pilot
run again. A crash, a counted collapse or a server that does not start with
more than one slot is not retried past: this phase then does not run as
registered, and a dated revision is registered before any Phase P data.

**What the harness must do.** Beyond what Phase N's harness does:

- `D_RUN=p1` and `D_PILOT=load-p1` in `bench/run_d.sh`, the eight arms in one
  8 x 8 Williams square, seed 20261228, the blocks checked against
  `analysis/p_predictions_output.md`'s.
- A thinking state per arm, the `-think0` suffix, in place of the run-wide
  `BENCH_THINK`; and Phase P's own branch of the runner's checks for
  `BENCH_PROMPTS=h100`, which now refuse `-c<N>` arms, thinking off and a run
  without resume, keeping every other part of Phase N's argv and refusing
  `-kvu` and `--kv-unified-per-slot`.
- Streamed requests at N in flight, with Phase N's stream records (the first
  token, the first answer chunk and the last reasoning chunk), where the
  runner's `-c<N>` path now sends unstreamed requests.
- The worker's slot: an id set by the pool's initializer, sent as `id_slot`
  and recorded per row; the log's per-slot counts matched against the rows.
- A preflight and a load pilot that confirm the kernel log can be read and
  refuse the run otherwise.
- The crash classes, exposure and retries of Rules at two and four in flight,
  and the collapse detector and its exemption as Collapse states them, each
  rule in `analysis/p_predictions.py` (`collapse`, `same_up_to_rotation`,
  `counts_against`, `crash_class`) applied as it stands there.
- The report, `analysis/p_report.py`, with the families, rules, decision,
  predictions and the described figures, reusing `full_load_window`, which
  reproduces its output byte for byte from the run's directory.
- Tests that loop over all eight arms, and each new guard with a mutation in
  `tests/mutate.py` that the suite kills.

**Not in this phase.** The old file; depths other than 2; thinking off at two
or four in flight; eight or more requests in flight; a unified cache; long
prompts; responses past 2,048 tokens; the power limit; the clock offsets;
Qwen3.6; the quality of the text beyond the described grading.

### Phase P results, 2026-12-18

Run `results/p1_20261218_092059`, on main at 546b380, after the load pilot
`results/pilot/pload_20261218_080049` on the same commit, which the driver's
control accepted (`p_control_check.txt`). The driver wrote env.txt at 10:31:17
on 2026-12-18, after its preflight's serial test suite, and `RUN_COMPLETE` at
16:28:45; its chain started at 09:20:29 and started it at 09:20:59. Report:
`analysis/p_report_p1_20261218_092059.md` (`analysis/p_report.py`, which
reproduces it byte for byte from the run's directory). The note under its
title, that the runner that ran is not byte-identical to
bench/retest_runner.py in this tree, refers, as of 2026-12-23, to PR #73,
merged after the run, which changed how the runner starts and stops servers;
the run's manifest records the sha256 of bench/retest_runner.py at 546b380.
Grades: the run's `n_grade.json` (`analysis/n_grade.py`, after the run). The
figures below that the report does not print are `analysis/p_results.py`'s.
None of them is registered, and every sentence that gives a computed
measurement is marked (computed, unregistered); dates, times of day, commits
and the count of pilot chains, read from the files, are not. The run gives
verdicts. The registration (PR #67) merged at 2026-12-17T12:32:12Z, as GitHub
records it (5a74060), before the first pilot chain started at 22:26:15 on
2026-12-17 (+08:00).

Three pilot chains ran before it. The first, on 3f4bc4b from 22:26:15 on
2026-12-17, stopped at the driver's preflight before any request: two tests
failed when the suite ran serially, as the preflight runs it, where the
parallel runner had passed (fixed in PR #69). The second, on 2d36292 from
04:01:41 on 2026-12-18, wrote `results/pilot/pload_20261218_040141`, which the
control refused in the four arms at two and four in flight: it read the CPU
list of `taskset -c 0-7`, which the driver puts before the server, as the
server's `-c` (fixed in PR #70, which also gave the tests' servers the
driver's pinning). The pilot is kept as the record of the refusal. The third,
on the run's commit from 08:00:49, wrote
`results/pilot/pload_20261218_080049`, which passed. Neither pilot's
`kernel.log` holds an Xid or NVRM line. The chain scripts and their logs are
in `results/chain_p_20261217`.

**Requests and crashes.** 6,400 of 6,400 requests counted: eight arms, eight
blocks, 100 prompts, every arm-run at its first attempt, so both retry rounds
had nothing to send, and no arm-run at two or four in flight held a `Drafts
may degrade` line. No server crashed and nothing hung: no P, D or O crash in
any arm, and the crash rule finds none of the four MTP arms failing. This does
not show #33673 absent. By the rule the registration applies to the pilot (20
requests without a crash rule out at 95 % only a rate above 0.139,
1 - 0.05^(1/n) for n requests), the 3,200 requests of the MTP arms rule out
only a per-request crash rate above 0.00094, and the 1,600 at two and four in
flight only one above 0.00187 (computed, unregistered). The run's `kernel.log`
reads `-- No entries --`: that it could be read rests on the preflight's check
alone. Each arm-run's power limit, nvidia-smi's `power.limit`, was read before
and after it, 128 reads over the 64 arm-runs, all at 420 W (computed,
unregistered); the limit the driver enforced was read by the chain alone, at
its start and its end, 420 W both times; the `gpu_state` files record 420 W;
`telemetry.csv` has no power limit column. These and every power figure below
are the board's own readings through NVML (nvidia-smi), with no external
meter.

**Family T's prompts.** Eight were left out, each because both thinking-off
arms answered it in fewer than 32 tokens in every block; 92 remain.

**Known negative.** It holds: of the 400 pairs of arm and prompt at one in
flight, each judged on its eight blocks, none had a text that differed between
blocks.

**T** (98.33 %), over 92 prompts and eight blocks. T1, thinking off, depth 2
against no speculation: 1.5037 (1.4594 to 1.5495): faster. T2, thinking on:
1.4567 (1.4165 to 1.4980): faster. T3, T1's ratio over T2's: 1.0323 (1.0155 to
1.0494): larger; MTP's gain at depth 2 is larger with thinking off. Thinking
off's responses are shorter: median 230 and 208 tokens without speculation and
at depth 2, against 624 and 639 with thinking on, each a median over all 100
prompts' requests, not T's 92, and T3 compares two gains each over its own
state's text. A median is the report's: of an even count it can fall on a
half, which the report's format rounds to the even integer, not half up as the
predictions are scored; thinking off's 230 without speculation is such a
median (half up, 231; computed, unregistered).

**F** (98.75 %), the arm-run the unit, over eight blocks. F1, two in flight,
the rate while the server is full: 1.2252 (1.2200 to 1.2303): faster. F2, four
in flight: 1.1873 (1.1797 to 1.1949): faster. F3, F1's ratio over the whole
arm-run's at one in flight: 0.8942 (0.8908 to 0.8976): smaller. F4, F2's over
the same: 0.8665 (0.8608 to 0.8723): smaller. Each interval is over blocks
alone and, as registered, holds for these 100 prompts in the file's order. As
registered, the time between requests is unmasked at one in flight and partly
masked at two and four, which moves F3 and F4 toward 1. The load at two and
four in flight is closed-loop at a fixed concurrency: each worker sends its
next request when its last one ends; it is neither MLPerf's Server scenario,
with Poisson arrivals, nor its Offline one. The registered description of the
text at two and four in flight, the share of prompts whose text was the same
in every block and the same as the arm's at one in flight: 2, 1, 0 and 1 of
100 prompts (no speculation and depth 2 at two, then at four; the report's).
The same in every block alone: 4, 2, 0 and 1 (computed, unregistered). Either
way F compares different token sequences in different blocks.

**Collapses.** One counted: the baseline at four in flight in block 0 on
`dolly9377_brainstorming`, a phrase repeated to the cap of 2,048 tokens. A
collapse holds back an F only in its MTP arm, so F2 and F4 are judged with it;
with block 0 left out they are 1.1877 (1.1787 to 1.1969) and 0.8669 (0.8601 to
0.8738) over 7 blocks. Listed and not counted, as every collapse at one
request in flight: depth 2 with thinking off on `he123_code` in all eight
blocks, by the acceptance rule, 321 of 336 drafted tokens accepted in each
block (the counts computed, unregistered). It is not a loop: the same response
of 490 tokens (computed, unregistered), ending at stop, in every block, and in
Phase N, with Qwen4's file at depth 2, it was the prompt of highest acceptance
among requests that drafted at least 256 tokens (0.9048). It stays in family
T; without it T1 is 1.5008 (1.4566 to 1.5464) over 91 prompts, faster
(computed, unregistered).

**Unregistered: loops the detector did not count.** The registered repeat rule
reads units of 1 to 16 characters. The search with units of 17 to 64
characters is not registered: it was written after the run, in 0c3e19e. It
finds two more loops to the cap in the MTP arms, both on
`dolly1294_classification`: at two in flight in block 6, a unit of 17
characters, and at four in block 3, 20; they accepted 0.67 and 0.65 of their
drafted tokens, against 0.6080 and 0.6102 of all drafted tokens in their arms
(computed, unregistered). The baseline at four in flight holds 2 more, on the
same prompt, in blocks 3 and 5, units of 35 and 34 characters (computed,
unregistered). They are the counted one's kind of failure. With every block
that holds a loop, counted or not, in one of an F's arms left out, F1 is
1.2255 (1.2194 to 1.2316) over 7 blocks, F2 1.1872 (1.1742 to 1.2003) over 5,
F3 0.8944 and F4 0.8664, each with its verdict unchanged (computed,
unregistered). Had the repeat rule read units of up to 20 characters, both MTP
loops would have been collapses (computed, unregistered).
`dolly1294_classification` collapses in no response at one in flight by either
search, so neither would have been exempt; by Collapse no F would have been
judged, and predictions 5 to 7 would not have been scored. The verdicts stand
by the rule as registered, units of 1 to 16 characters.

**Predictions.** 1, the known negative holds: correct. 2, T2 faster and
rounding to 1.42 to 1.51: correct, 1.4567 rounds to 1.46. 3, T1 faster:
correct. 4: nothing to score. 5, F1 and F2 faster: correct. 6, F4 below 1:
correct. 7, F3 below 1: correct.

**Described, not judged.** Thinking off against thinking on without
speculation, per prompt: 1.0109 (1.0082 to 1.0135), over different text; over
the first k tokens of both responses 1.0000 (0.9985 to 1.0015). A whole
response took a median of 1905.6 ms with thinking off against 5050.3 ms with
thinking on, whose first answer chunk came at 1845.2 ms over the 776 requests
that had one (24 had none). Each request's own decode rate at two and four in
flight, median, per prompt and pooled: no speculation 106.50, 106.35 and
105.88 tok/s at two, 75.90, 75.39 and 75.26 at four; depth 2 138.58, 139.73
and 131.29 at two, 96.38, 96.64 and 91.19 at four. Drafted tokens accepted:
0.6040 at one in flight with thinking on, 0.6737 with thinking off, 0.6080 and
0.6102 at two and four; by draft position 0.778 and 0.581 at one in flight
with thinking on. Tokens a verification step at one in flight, 2.2072 with
thinking on and 2.3435 with it off, a step costing 1.5964 and 1.6052 times the
baseline's time per token; at two and four in flight the log prints no step
count for a request, only its task's mean accepted length, and none was
derived. Every arm-run's queue was the prompt file's order. At one in flight
11 requests' first streamed token came later than 3 times the median, all at
depth 2, 10 of them on `dolly40_summarization`, 6 with thinking off and 4 with
it on, whose prompt, 775 and 774 tokens, is the longest, and the rest on
`dolly6162_summarization`, the third longest (the prompts' lengths and the
split computed, unregistered): prompt processing; none at two or four.

**Lines of the report fixed after the verdicts were printed.** The report at
546b380 printed the families, the verdicts and the predictions in the same
output as the two lines below, and, by the operator's account, that output was
read before any fix; no file records when, since the fixes and the run's data
were committed together in 0c3e19e. No verdict or prediction reads either
line. Each request's own decode rate at two and four in flight printed tokens
per millisecond labelled tok/s (0.11, 0.14, 0.08 and 0.10; computed,
unregistered); it is now tokens per second. The decode windows' clocks, power
and power cap counted a telemetry sample once for every request decoding at
that moment, so at two and four in flight a sample counted up to two or four
times. As `analysis/p_report.py` at 546b380 prints them on the run's
directory, the power cap held in 201 of 5,681, 346 of 4,495, 435 of 7,726 and
423 of 6,516 samples (computed, unregistered); each sample now counts once in
its arm-run, so the power cap holds in 102 of 2,915, 176 of 2,326, 111 of
2,001 and 109 of 1,690 samples (no speculation and depth 2 at two, then at
four). The fix also changed the baseline's clock and power means at four in
flight, from 1918 MHz and 376 W to 1917 and 375; the other arms' are the same
as printed (computed, unregistered). Items the registration lists as described
and the report lacked were added at the same time, in 0c3e19e, each defined
then: thinking off against on over the first k tokens, each request's own rate
per prompt and pooled, acceptance by draft position, a step's tokens and cost,
and the queue order; none is judged.

**The harness's reading of a rule changed after the verdicts were printed.**
Family T's left-out rule in the harness at 546b380, written before any data
(e574dfa), read the four arms at one in flight alone; it now reads every
counted request, as Rules states it (0c3e19e). The sentence of the rule in
Rules is unchanged since the registration's first commit, 76f2cab, and the
registration's text since its merge, 5a74060. Every reason for each prompt
left out comes from the two thinking-off arms, so the same eight prompts are
left out under either reading, and the families and verdicts are the same.

**Registered contingencies that did not arise.** Both retry rounds had nothing
to send; no `Drafts may degrade` line appeared at two or four in flight; the
changes to Phase I's crash classes had no crash to apply to; and the six-block
fallback was not used, the estimate's low end being 6.8 h.

**The grades.** HumanEval passed: 80 and 80 of 80 at one in flight with
thinking on (no speculation, then depth 2), 72 and 72 with thinking off, 75
and 76 at two in flight, 75 and 76 at four. GSM8K lenient: 80 of 80 in every
arm; strict 54 to 72.

**Time.** The square took 5.94 h from its first server's start to its last
answer (computed, unregistered), under the registered estimate of 6.8 to
7.9 h; all 64 arm-runs and 6,400 requests ran. Thinking-off responses ran
shorter than the estimate's low end assumed: a mean of 253 and 246 tokens
without speculation and at depth 2, against Phase N's answers' 388 (computed,
unregistered). A block's time here is the square's, from its first server's
start to its last answer, over its eight blocks: 44.6 min, against the
estimate's 50.8, 6.2 min less (computed, unregistered). The two thinking-off
arms took 3.10 min a block less than estimated, 3.50 and 2.40 min an arm-run
against 5.2 and 3.8, and the four arms in flight 3.26 min less, 6.08, 4.86,
4.18 and 3.53 min against 7.1, 5.7, 4.9 and 4.2 (no speculation and depth 2 at
two, then at four); the two arms with thinking on at one in flight took 10.25
and 7.39 min, as estimated (10.3 and 7.4) (computed, unregistered). The rest
of a block, the time between arm-runs, the servers' stops, starts and
warm-ups, took 2.4 min, as estimated (2.4); the estimate's rows, each rounded,
add to 51.0 min (computed, unregistered). An arm-run here is its first
request's start to its last answer, the mean over its blocks. The estimate
decided only the number of blocks, eight, before any data; no registered rule
changed because of the time.

**Activity on the host.** `HOST_ACTIVITY.txt` found none of the processes it
looks for outside the driver's tree, at the start or the end. One Claude Code
process was running at both snapshots (`ps_start.txt`, `ps_end.txt`): the
operator's agent session, which by the operator's session logs made no tool
call during the run and posted messages at 15:06:41 and 16:02:00, in answer to
prompts the operator entered (`docs/session_activity.json`). The host's
journal shows 3 SSH logins of the owner's account open during the run
(`docs/host_journal.json`); what ran in them is not recorded. The driver
zeroed the clock offsets at 10:31:15 and restored them at 16:28:45
(`offsets.txt`).

**Decision.** None, as registered: no outcome changes a setting of later
phases. Each verdict is a statement about the new file at depth 2 on Phase N's
build; the README's setting for thinking off and requests in flight, the old
file at depth 1, stands and was not run here.

#### Deviations from Phase P's registration

One row a change made to what the registration states, or a reading of what it
does not state. The report at 546b380 prints the families, the verdicts and
the predictions the same as the committed report.

| registered text | what was done | reason | timing | commit | effect | both readings shown |
|---|---|---|---|---|---|---|
| each request's own decode rate at two and four in flight, per prompt and pooled (described) | its median, printed in tokens per millisecond labelled tok/s (0.11, 0.14, 0.08 and 0.10), now in tokens per second; the per-prompt and pooled rates added | the exponential of a log rate in tokens per millisecond was not multiplied by 1,000 | after the verdicts were printed and, by the operator's account, read | 0c3e19e | none: no verdict or prediction reads it | yes |
| clocks and power in decode windows (described) | each telemetry sample counted once in its arm-run, not once for every request decoding at that moment | at two and four in flight a sample was counted up to two or four times | after the verdicts were printed and, by the operator's account, read | 0c3e19e | the power cap's counts at two and four in flight and the baseline's means at four; no verdict reads them | yes |
| thinking off against on over the first k tokens; the queue order that ran; acceptance by draft position, tokens a step and step cost (described) | added, each defined then; tokens a step and step cost at one in flight only: at two and four the log prints no step count for a request, only its task's mean accepted length, and none was derived | the report at 546b380 lacked them | after the verdicts were printed and, by the operator's account, read | 0c3e19e | described only | no: the report at 546b380 printed none of them |
| a prompt is left out of family T if any counted request for it fails the 32-token or ending rule (Rules) | every counted request read; the harness at 546b380, written before any data (e574dfa), read the four arms at one in flight alone | the harness did not follow Rules, whose sentence is unchanged since 76f2cab | after the verdicts were printed and, by the operator's account, read | 0c3e19e | none: the same eight prompts and the same verdicts either way | yes |
| none: the repeat rule reads units of 1 to 16 characters (Collapse) | a search with units of 17 to 64 characters, unregistered | a recompute after the run found loops with longer units | after the verdicts were printed and, by the operator's account, read | 0c3e19e | none by the registered rule; read to 20 characters, no F would have been judged | yes |
| Collapse lists every collapse in an MTP arm and reads the 1-in-flight thinking-on responses only as evidence for an exemption; it states no effect of a collapse at one in flight on family T | listed, not counted; the registration counts a collapse only at two and four in flight, where it gates F | the registration states no effect of a collapse at one in flight on any family | before any data | e574dfa | `he123_code` stays in family T | yes: T1 with and without it |
| the pilot keeps counts and the checks' outcomes, not the timings of a request (Load pilot) | each pilot row keeps prompt_ms: 112 of the two pilots' 112 rows | Phase G's pilot row, which keeps it to update the cost and the limits, was inherited | before any data | c95b9c7 | none: the pilot enters no verdict | not applicable |

## Appendix, 2026-12-22: builds, files and clock states across phases

Written after Phase P's results; it changes nothing above it. "Host and build
(host A)" names the build and files of the first phases, and later phases ran
others, which their own sections name. From the arm-runs' command lines and
records, as `analysis/disclosures.py` reads them:

- llama-server builds: a274a3948 in Phases A, A2, D, E, F, G and H; that
  commit with #33778 cherry-picked
  (`docs/builds/a274a3948-pr33778.PROVENANCE.txt`) in Phases H, M, I, J and K;
  upstream 4897f0762 (`docs/builds/4897f0762-upstream.PROVENANCE.txt`) in
  Phases N and P. Phases L1 to L3 and B ran llama-bench from a274a3948.
- Model files: Qwen4's UD-IQ4_XS file of revision 85a51187 in Phases A, A2, D,
  E, F, G, H, M and J; the file with the MTP layer of 2026-12-07 in Phases M,
  I, J, K, N and P; Qwen3.6's in Phase N.
- Clock offsets: A2's, D's, E's and F's `gpu_state.txt` record offsets of +100
  and +800 (Phase A kept none), and Phase G's section records that Phases A
  and D to F ran with them; each run of Phases G, H, M, I, J, K, N and P read
  both back as zero before its arms (`gpu_state_zeroed.txt`) and again at its
  end (`gpu_state_after.txt`). The erratum of 2026-12-05 says every later
  phase "refuses to run in any other state" than the offsets'; from Phase G
  on, the owner's decision Phase G's section records ("The Xid 109 hang, and
  stock clocks for the whole phase") replaced that.
- Upstream llama.cpp: the state on 2026-12-22 of each issue and pull request
  the README cites, and which build holds each merged one, is in the README's
  table "Upstream llama.cpp" and in `docs/upstream_status.json`; a state a
  section above gives is as of the day that section names.

Host activity the sections above leave out or misstate, found on 2026-12-23 by
an audit of every earlier phase and a review of it. Each fact names its
source. The operator's session logs are the Claude Code transcripts of the
host's sessions, kept on the host and not in this repository; what they say
cannot be checked from the repository. Their counts and times are
`docs/session_activity.json`, which `analysis/session_activity.py` makes from
them; SSH logins, system jobs, VS Code Server's version checks, downloads,
extension hosts and agent-host lines, and apt's transactions are
`docs/host_journal.json`, which `analysis/host_journal.py` makes from the
host's journal, VS Code Server's logs and apt's history.

- L1, 12-05, its runs from 00:40:28 to 01:17:27
  (`results/l1_20261205_004021/index.tsv`): the erratum to the L1 and L2
  results says only that whether the sessions did other work during L1 was not
  checked. 1bdd125 at 00:52:11, 84a4f05 at 00:54:47 and 1ea23a1 at 01:01:43
  are the commits of that time the history still holds (git's committer
  dates); the host's reflog records others of that time that no branch holds
  now. By the operator's session logs, the session that started the runs made
  45 tool calls during them, 4 of them with `MEASUREMENT_OVERRIDE=1`, which
  passes the host's guard against CPU-heavy commands during a measurement (the
  first, at 00:52:35, a call to GitHub's API), and ran 5 subagents, which made
  200 tool calls from 00:50:57 to 01:12:27. llama-bench ran with `-t 12`,
  every vCPU, in 38 of its 46 runs, and the threads block's other 8 with 8, 4,
  2 and 1 threads (`index.tsv`). Three background shells the session had
  started before the run were still running in it: one from 00:29:52 to
  00:55:04, a loop that tried an SSH connection to another machine between
  sleeps of 5 to 30 s; one from 00:32:35 to 00:41:21, a command that ran this
  repository's unit tests `tests.test_harness_invariants`, started in the
  foreground and then moved to the background by the operator; and one from
  00:36:47 to 00:42:01, a 300 s sleep and then pings. L1's first llama-bench
  run, from 00:40:28 to 00:41:18, fell inside the second of these; its pp512,
  1,050 tok/s, was the lowest of the engram block's eight. The block's other
  three runs with the same arguments (`-lzm off`, the table mapped and
  prefetched at load, not copied into memory) gave 1,490, 1,722 and 1,878
  tok/s, rising in order, the first of them after that shell had ended, so how
  much of the first's shortfall the shell caused is not identified. L1's
  figures were measured with this activity on the host.
- F: its section says what the owner's SSH sessions ran is not recorded. Its
  `ps_start.txt` records `btop` (pid 3994131) under one session's shell, 2 s
  old at that snapshot, and `ps_end.txt` records none; how long btop ran, and
  whether it queried the card through NVML, is not recorded.
- J1, K1 and N1: by the operator's session logs, the session that started each
  made tool calls after the command that started it and while the driver's
  preflight ran, the last of them before the run's samplers started
  (`telemetry.csv`'s first row), so before any server or request of the run:
  J1 10 calls, from 06:18:55 to 06:24:13 on 12-13; K1 8, from 15:52:03 to
  16:09:59 on 12-14, and its subagents 187; N1 11, from 10:30:15 to 11:00:49
  on 12-16, and its subagents 154. Commits were made then, by git's committer
  dates: c35d9d6, 7873e53 and 46063b0 in K1's, the first two changing
  `analysis/k_report.py`, and six in N1's, from 5366531 at 10:37:58 to 1a7c462
  at 11:00:28, `analysis/n_report.py` among what they change. Phases A and D
  registered that the session that starts a run makes no tool call until it
  ends; the sections of J, K and N do not restate that, and do not mention
  these calls.
- M, its run from 16:45:50 on 12-10 to 01:13:24 on 12-11 (the run directory's
  stamp and `RUN_COMPLETE`): by the operator's session logs, the session read
  the last lines of the chain's log with `tail` at 19:25:18, a tool call
  during the run, which M's section does not mention (Phases A and D
  registered that the starting session makes none; M's section does not
  restate that).
- Summaries and compactions, which L3's section counts as activity on the
  host: besides L3's two, the logs show N1's session compacting its
  conversation at 10:52:31 and P's writing a summary at 09:23:37, both during
  the preflight.
- Messages: each session's reply to the command that started its run aside
  (within 60 s of it), by the operator's session logs the session posted
  messages, and made no tool call, during B (19:40:49 on 12-05), D1 (19:26:31
  on 12-06), D2 (00:42:07 and 00:42:19 on 12-07) and P (15:06:41 and 16:02:00
  on 12-18), each within a minute of a prompt the operator entered.
- SSH logins (`docs/host_journal.json`): the owner's account, by public key,
  had logins open during the measured parts of L1 and L2 (one login, open from
  00:07:05 to 02:34:11 on 12-05), B (1), D1 (4), D2 (5), D3 (1), F (9), H (3),
  M (2), I (2), K (3), N (2) and P (3); the one of L1 and L2 was a VS Code
  Remote connection (a log directory of the VS Code server on the host is
  stamped within 60 s of its start), whose extension host, with Copilot Chat,
  Git, GitHub Pull Requests and Claude Code among its extensions, was up from
  00:07:07 to 02:34:10 and activated no extension while either was measured
  (the server's logs on the host); the server's agent-host log of that
  connection holds 13 lines at 01:07:09, inside L1, each saying it deferred
  passive chat metadata; what ran in any of these logins, the VS Code
  connection's terminals and already-active extensions included, is not
  recorded, apart from what the process snapshots show under two of them: a
  shell and `btop` under one of F's, a shell and a `tmux` client under one of
  I's. B's and F's sections mention theirs; F's ten are the 9 here and one of
  its preflight. Logins were also open during the preflights of F, J1, K1 and
  N1 and closed before the measured part.
- System jobs (the same record): the system manager started these services in
  measured parts: D2 (dpkg-db-backup 00:00:11, apt-daily 00:18:51, fstrim
  00:54:56); E (man-db 10:18:41); F (apt-daily 17:49:50,
  systemd-tmpfiles-clean 19:11:38); H (man-db 03:57:21); M
  (systemd-tmpfiles-clean 19:11:51, apt-daily 23:09:21, dpkg-db-backup
  00:00:26); I (apt-daily 09:49:26); J (apt-daily-upgrade 06:46:41, man-db
  06:55:51); K (apt-daily 18:37:26, systemd-tmpfiles-clean 19:12:37,
  dpkg-db-backup 00:00:01). E's and F's sections mention theirs. In no
  measured part did cron run a command or the user's manager start a service,
  and apt, by its history, upgraded `libunbound8` in J's, from 06:46:42 to
  06:46:43.
- VS Code: the host runs the VS Code server's agent host, whose update check
  Phase A's section records inside that run. By its log (in the same record),
  a check fell in the measured parts of L3, A, D1, D3, E, H, M, I, J, K and N;
  L3's section, which names two processes as working unasked, does not name
  it. H's check found a new server: 235,133,319 bytes were downloaded and
  installed from 04:12:52 to 04:12:58 on 12-09, while
  `spec-mtpe-n2-pr33778__rep3.json`'s requests ran, across the end of one
  request, the whole of the next and the start of a third. Their decode rates
  were 1.27, 0.02 and 0.68 % below the medians of the same prompts' in the
  arm's other five repeats, and the second's prompt took 168 ms against 145 to
  151 ms in those.
- Claude Code: D1 to N1's process snapshots (`ps_start.txt`, `ps_end.txt`)
  each record two `claude` processes, one of them open since 11-26, the start
  L3's section gives for the idle session in another directory, so it ran
  through every earlier run as well; that session's transcript has no
  timestamped record after 01:10 on 12-03, though metadata was written to it
  later, as L3's and A's sections say. Claude Code also updates itself on this
  host (a version of 313 MB was written at 04:53 on 12-15, between Phase K's
  run and Phase N's) and keeps only its newest versions, so whether it fetched
  one inside a measured part cannot be told.
- K: `analysis/k_report.py` changed after the run ended at 00:49:01 on 12-15
  (`RUN_COMPLETE`), in e597d2c at 01:04:06, f534865 at 02:44:40 and d11ceeb at
  03:42:05 (git's committer dates); by the operator's session logs, no session
  or subagent output showed k1's data between the run's end and the report's
  merge at 08:19:42 on 12-15; what was read outside those sessions is not
  recorded.
- The pilots, Phase M's smoke test among them (`results/pilot`), the
  diagnostic replays under `results/diag` and the runs under
  `results/set_aside` are not among these runs, and this appendix does not
  list what ran during them.
- The tool calls during L2, F and G are in their own sections or errata, those
  during L1, J1, K1, M and N1 are above, and the session logs show no tool
  call during any other of the 19 runs `docs/session_activity.json` lists; of
  the background tasks whose end they record, none ran in the measured part of
  any run but L1's; the two shell loops of Phase D's erratum, which ran during
  phases up to D3, are not among them.

## Phase Q: MTP at the file's default sampling, on Phase N's build

Registered before any Phase Q run or load pilot: none had taken place when this was first committed. Its probe had run (`bench/q_probe.py`), and every planning figure below is printed by `analysis/q_predictions.py` from the probe's `summary.json` (sha256 `13adcd0ac657634cf0425b096dc0b9781019fb7674a379318c8c142adb104a66`, in `results/probe/qprobe_20261223_201353`) and its `requests.jsonl` (sha256 `2c86d1bbf800419a41b2ea44f826334a0cf84d8f3f18fc4754e172ca0b0e16f3`) and Phase N's and Phase P's committed records; `python3 analysis/q_predictions.py --probe <dir> --section` prints this section whole.

**What the probe already measured.** Every task prompt it sent is one of the run's 100. Its part C sent 20 of them without speculation and at depth 2 with either drafts at seeds 42, 43 and 44, and at depth 1 with greedy drafts and at depth 3 with either at seed 42 alone, so the planning figures for depths 1 and 3 come from one seed. It also saw each known negative hold on part of the run: part D gave the same texts on two fresh servers for each of 7 arm types on 2 prompts; part C's seed 43 against seed 42 without speculation, KN2's contrast, was 1.0014 (0.9974 to 1.0054, 99 %) on 20 prompts; and in part E, at temperature 0, each of its 10 texts equalled Phase N's.

**Why.** Every phase so far that sent requests sent temperature 0. This file's GGUF sets the server's default sampling to temperature 1.0, top_k 20 and top_p 0.95, and llama.cpp adds min_p 0.05: a request that names no sampling runs with them. This phase asks what MTP gains there, at which draft depth, and with which draft sampling.

**Questions.** On Phase N's build, file and argv, at stock clocks and 420 W, on Phase H's 100 prompts with responses of up to 2,048 tokens, streamed, one request at a time, thinking on, at the file's default sampling: (G) MTP at depths 1, 2 and 3 with greedy drafts and at depths 2 and 3 with probabilistic drafts against no speculation; (R) whether another of them is more than 2 % faster than depth 2 with greedy drafts, the setting; (D) probabilistic against greedy drafts at depths 2 and 3.

**Arms.** Eight, in one invocation of the driver:

1. `baseline-u4897f07-mtp1207-t1`
2. `baseline-u4897f07-mtp1207-t1-s43`
3. `spec-mtpe-n1-u4897f07-mtp1207-t1`
4. `spec-mtpe-n2-u4897f07-mtp1207-t1`
5. `spec-mtpe-n3-u4897f07-mtp1207-t1`
6. `spec-mtpe-n2-u4897f07-mtp1207-t1-prob`
7. `spec-mtpe-n3-u4897f07-mtp1207-t1-prob`
8. `spec-mtpe-n2-u4897f07-mtp1207`

Arms 1 to 7 send temperature 1.0, top_k 20, top_p 0.95, min_p 0.05 and seed 42 (arm 2 seed 43) in every request and the warm-up; arm 8 sends Phase N's body. A `-prob` arm differs from its greedy partner only in `--spec-draft-sampling probabilistic`.

**Schedule.** One 8 x 8 Williams square, the runner's rows shuffled with `random.Random(20261230)`. The design is 8 arms in 8 blocks, by the cascade fixed before the probe, the first of these three within the limit being taken: 8 arms in 8 blocks would take 9.28 h, 8 arms in 6 blocks 6.96 h, and 6 arms (arms 7 and 8 dropped) in 6 blocks 5.33 h, against a planning limit of 10.0 h. An overrunning run finishes, its retry rounds included.

**Rules.** Phase I's crash classes and rule as Phase N applied them: each of arms 3 to 7 is tested against arm 1 alone, by the one-sided exact binomial p of its share of the two arms' D and O crashes against its share of the prompt tokens the two sent, and fails below 0.05; an arm that fails is not judged, nor any comparison that uses it; arms 1, 2 and 8 have no such test, and their crashes are listed. Per-request resume and two retry rounds. A request unanswered within 120 s while its server lives is a hang. A request counts only when it passes Phase N's checks of its server and Phase I's checks of a streamed request, its `-lv 4` sampling line, which gives no seed, has its arm's temperature and, above 0, top_k, top_p and min_p, its row records its arm's body, its server's warm-up line gives the arm's sampling, and its server's `/props` gives the file's defaults with llama.cpp's other samplers off. A prompt is left out of every comparison of G, R and D if any counted request of arms 1 to 7 fails Phase A's 32-token or ending rule, and out of KN2 if a counted request of arm 1 or arm 2 does. A comparison keeps a prompt with 5 of 8 blocks (4 of 6) in which both of its arms' requests counted, which is not Phase N's rule (three quarters of the blocks, rounded up), and is judged when at most 10 of the 100 prompts are not kept.

**Rates and estimates.** A request's rate is `predicted_n / predicted_ms` from its final `timings`, decode alone, as in Phase N. A comparison takes, for each prompt and block in which both of its arms' requests counted, the log ratio of the two rates; its estimate is the exponential of the mean over the prompts kept of each prompt's mean over those blocks; its standard error is from the variance of the prompt means and of the block means (Phase A's two terms), with Welch-Satterthwaite degrees of freedom; and its interval is a two-sided t interval. Arms 1 and 3 to 7 send seed 42 with every prompt, so their blocks repeat the same draws: the intervals cover timing and prompts, not another seed.

**Known negatives.** KN1: within each arm, a prompt's texts across the blocks that enter it. A request does not enter it when it does not count, or is sent in a retry round, at a second attempt, on any server after its arm-run's first, or after a stream of its arm-run broke on a live server; the runner records each request's standing (`kn1_excluded`). An arm's prompt is judged when at least 5 of its 8 blocks (4 of 6) enter, and an arm with more than 10 prompts not judged is not judged. At most 1 % of the judged arm-prompt pairs may differ, pooled over the arms of 1 to 7 that KN1 can judge, an arm that failed the crash rule among them (arm 8, at temperature 0, has KN3 for its own check). A failure withholds every verdict; an arm that cannot be judged withholds itself and the comparisons that use it. KN2: arm 2 against arm 1 at 0.99, a closed interval that must contain 1; a failure, or KN2 not judged (arm 1 or arm 2 not judged leaves it so), withholds every verdict. KN3: per prompt, arm 8's texts in the blocks where it counted (at least 5 of 8) against Phase N's depth-2 text of the prompt; a prompt with fewer such blocks, or whose Phase N texts differ across its six blocks, is not judged; KN3 holds when at least 99 % of the judged prompts have every text equal, and is not judged with more than 10 prompts not judged. Not a gate: if it fails or is not judged, arm 8's rate against Phase N's arm, described below, is void, and nothing else.

**Families.** G at 0.99: arms 3 to 7 against arm 1, each eligible where the lower end of its interval is above 1.01. R: arms 3, 5, 6 and 7 against arm 4, each a one-sided t test of the mean log ratio against ln(1/0.98), Welch-Satterthwaite degrees of freedom; Holm at a family-wise 0.025 with m 4 fixed, a comparison not judged taking p 1. D at 0.975: D1 arm 6 over arm 4, D2 arm 7 over arm 5. In G and D a comparison's verdict is faster when its interval lies above 1, slower when below 1, and otherwise not shown.

**A request's predecessor (#34210).** The probe's known positive for it, a cold server against a warmed one with greedy drafts at depth 2 and the issue's sampling parameters (temperature 1.0, top_k 20, top_p 0.95, seed 42, n_probs 1), with min_p, which it does not name, at llama.cpp's 0.05, was read on the text: it differed on none of 5 prompts, so by the probe's rule, written before it ran, its readings of a predecessor's effect are reported as uninformative. Its draft counts (`draft_n` and `draft_n_accepted`) differed on 4 of 5. The same predecessor twice gave the same text in 15 of 15 pairs and the same draft counts in 15. Then each of 5 prompts, answered after the warm-up and the prompt before it in the file, was compared with itself answered on a cold server, after the warm-up and another prompt, and after the warm-up and every prompt before it. The number of prompts that differed, in that order, was: with probabilistic drafts at depth 2, in text 5, 5 and 5 and in counts 5, 5 and 5; with greedy drafts at depth 2 and temperature 1.0, in text 0, 0 and 0 and in counts 3, 4 and 0; at depth 2 and temperature 0, in text 0, 0 and 0 and in counts 3, 1 and 0. All of this is stated beside that rule, not under it. In the run every prompt follows the same one in every block, the first the warm-up, so KN1 compares texts under one order. Every MTP arm's accepted drafts and rate, and any arm's text that depends on its predecessor, are for the file's order. A request sent again after a crash follows another order; it enters G, R and D, not KN1.

**Activity on the host during the probe** (its `HOST_ACTIVITY.txt`). The probe is not a measurement of record; its rates and lengths feed the planning figures. The operator's agent session made 87 tool calls while it ran, from 21:15:05 to 21:24:52 (UTC+8) on 2026-12-23, reading and editing files on the host, with no test, script or benchmark started (the session's logs, not in this repository). In that time part C ran its depth-3 servers at seed 42, greedy and probabilistic, and part D, which compares texts alone, its servers. Nothing was run again.

**Decision.** For requests at the file's default sampling, one at a time, thinking on, on prompts of Phase H's kind: among the alternatives Holm shows more than 2 % faster that are eligible in G, the one with the highest estimate in G, against arm 1; else depth 2 with greedy drafts if eligible; else the eligible arm with the highest estimate in G; else no speculation, if every comparison of G is judged. Equal estimates go to the first in R's order (arms 3, 5, 6, 7). With the verdicts withheld, with G2 not judged, or with no eligible arm and a comparison of G not judged, the setting is unchanged and no decision is made.

**No verdicts.** `analysis/q_report.py` computes none from a run that Phase N's paragraph "No verdict is computed from a run" would refuse, read with this phase's arms and its known-negative clause aside, or that fails Phase P's check of one request in flight; from one without a load pilot that passed at the run's commit, or at an ancestor that differs from it in this file alone, with no tracked file modified; without the clock offsets zeroed for the run and restored after it; without the kernel log read; without a record of every arm-run of the square; with a stop marker; without `ACTIVITY.txt`, below; or where one reason keeps half or more of the square's first answered attempts, a baseline's among them, from counting.

**Stopped runs and reruns.** The driver stops a run on a hang, a server with no warm-up, a failed zeroed check or a cause Phase D's "Stopped runs" names, its one-reason rule read per request, as "No verdicts" states it; a server that fails to load in a run is a crash, classed and retried like any other. A run that stops, or completes and gets no verdicts for a reason under "No verdicts" other than a missing `ACTIVITY.txt`, is committed with its cause and run once more from the start with the same seed, after a dated note of the cause; if that run gets no verdicts either, the phase reports none. The run judged is the first that completes with nothing under "No verdicts", whatever its verdicts are. But a completed run with no breach of the activity rule, whose KN1 failed, or whose KN2 failed or could not be judged, is not run again under this text unless its build, files, prompts, design or manifest settings were not the registered ones. A run with a breach of the activity rule, whatever else stopped it or withheld its verdicts, is run again only if no tool call or background task of the breach read a file of the run's directory other than the chain's log, one whose reads the logs cannot rule out counting as having read one; otherwise it is reported with its reason and not run again under this text. A run the operator or the agent stops, by a signal it sends or a command that ends it, meant to or not, is reported with its reason and not run again under this text; a stop from anything else, a lost terminal or a reboot that no signal or command of theirs caused among them, is run again as above. There is one rerun in all. A fault is a place where `analysis/q_report.py` does not do what this section says. It is fixed, every committed run of the phase is read again, which run is judged follows from that reading by the rules above, and the report as first printed is committed beside the new one, with a dated note. A fault is no reason to run again: once `analysis/q_report.py` has printed verdicts for a run, no further run is made, and if the fixed report finds no run to judge, the phase reports none.

**Activity during the run.** From `env.txt`'s date to `RUN_COMPLETE`, or, for a run that ends without it, to the driver's exit, no Claude Code session on the host, subagents included, makes a tool call but the starting session's reading of the chain's log (the log of the script that starts the driver), and none of their background tasks runs but the one that started the run. Before `analysis/q_report.py` first prints a run's report (the driver's `--retries` calls aside), and before any rerun, the session logs and the journal are read for this rule and for what stopped the run, and what they show is written to `ACTIVITY.txt` in the run's directory, a breach to `STOPPED.txt` too; no later reading of the logs or the journal changes which run is judged. SSH logins, system jobs and other activity found then are listed with the results.

**Scoring.** A range holds when the comparison's estimate, rounded half up to two decimals, lies within it, ends included; "more than 1 % faster" holds when the comparison is eligible; a D direction when D's verdict is it; R, where the setting is predicted to stay, when the decision is depth 2 with greedy drafts. A known negative is scored on its own status unless the run's build, files, prompts, design or manifest settings are not the registered ones; any other prediction is not scored when the verdicts are withheld or its comparison is not judged.

**Predictions.** Each range is the probe's centre times exp(+/- (1.96 sqrt(se_probe^2 + se_run^2) + s)): se_probe the standard error of the probe's mean log ratio over its prompts, se_run = sqrt(sigma^2 / 100 + Phase N's block term) with sigma^2 the probe's variance between prompts, and s 0.0044 the difference between the logs of Phase N's and Phase P's depth-2 gains on identical text; a direction, or the setting, is predicted where its probability is at least 0.8 at both ends of every range it uses and at both variances; the setting also needs depth 2's eligibility predicted.

- G1 (n1/base): range 1.26 to 1.35; more than 1 % faster, predicted.
- G2 (n2/base): range 1.33 to 1.49; more than 1 % faster, predicted.
- G3 (n3/base): range 1.28 to 1.50; more than 1 % faster, predicted.
- G4 (n2p/base): range 1.36 to 1.52; more than 1 % faster, predicted.
- G5 (n3p/base): range 1.29 to 1.50; more than 1 % faster, predicted.
- R: the setting is not predicted.
- D1 (n2p/n2): no direction predicted.
- D2 (n3p/n3): no direction predicted.
- KN1, KN2 and KN3 hold.

**Described, not judged.** The report also prints each G, R and D estimate (none where verdicts are withheld), the answered requests out of KN1, the collapses by Phase P's detector and G and the setting again without their prompts, arm 2's texts against arm 1's, crashes by class and requests not counted for their sampling; and, where KN3 holds, arm 8's decode rate over Phase N's depth-2 arm's: the exponential of the mean, over the prompts with 5 of 8 blocks counted, of arm 8's mean log rate less Phase N's, across two sessions and with no interval.

**Size and precision.** KN2's half-width on the log scale, with Phase N's block term for MTP against baseline and at the larger upper limit of the probe's between-prompt variance of the log ratio of seed 43 over seed 42, is 0.0033. Each G comparison's standard error, at the probe's variance and at its larger upper limit: G1 0.00622 and 0.00848; G2 0.01132 and 0.01548; G3 0.01610 and 0.02205; G4 0.01085 and 0.01484; G5 0.01464 and 0.02004.

**Load pilot.** Each arm twice, two arm-runs on two servers, each on Phase N's pilot prompts, with N's checks and `LLAMA_TRACE=1`: the accepted-draft lines live on every MTP server and absent on every baseline, no restore line; every request's `-lv 4` sampling line its arm's sampling, and every server's `/props` the file's defaults; each prompt's text the same in an arm's two arm-runs; arm 2's text other than arm 1's on some prompt, and each `-prob` arm's other than its greedy partner's on some prompt. In each arm-run, each MTP arm of arms 3 to 7 accepts at least half the probe's share of drafted tokens for its type: n1 0.347, n2 0.278, n3 0.224, n2p 0.290, n3p 0.233; arm 8 at least Phase N's pilot floor at depth 2, 0.256. Every load pilot is committed, and the run takes the newest. A pilot that fails on a fault of the harness, the build or the files is repaired and run again. Otherwise, a prompt whose texts in an arm's two arm-runs differ, each from a request KN1's rule would take (the pilot's `LLAMA_TRACE=1` aside), means this phase does not run as registered, and any other failure, a server crash or hang, the memory margin, an acceptance floor, a check of its sampling, or arm 2 or a `-prob` arm answering every pilot prompt as its partner, allows one more pilot after a dated note of its cause; a second such failure means the same.

**Not in this phase.** A temperature other than the file's and arm 8's 0; thinking off; depth 4; requests in flight; the old file.

### 2026-12-25: the report's program, before its first report

The run completed and its records were committed (983b8af) before a report was asked of `analysis/q_report.py`.
During the run the driver had asked it only which requests to retry (`--retries`), which prints no rate, text
or verdict; both answers were empty. A review of the program against this section, made without the run's or the
pilot's files, then found places where it did not do what this section says. They were fixed before the first
report, and no rate, response text or verdict of the run had been read. The recomputation without the prompts
that hold a collapse judged KN1 and KN2 again; it now keeps the run's. A server whose log names a file other
than Qwen4's withheld the verdicts but left the known negatives scored; it now counts as the run's files, as in
Phase N. A manifest's `arm_concurrency`, `arm_ctx`, `registered_tags`, `arm_server_bin`, `arm_target` and, in a
retry round, `only_tags` were not compared. KN1 with no judged pair was printed as holding.

### Phase Q results, 2026-12-25

Run `results/q1_20261224_162816`, on main at aa025fd2d, after the load pilot
`results/pilot/qload_20261224_143306` on the same commit, which the driver's
control accepted (`q_control_check.txt`). The driver started at 16:28:16 on
2026-12-24, wrote env.txt at 18:12:38 after its preflight, and `RUN_COMPLETE`
at 03:37:34 on 2026-12-25. The registration merged at 13:59:24 on 2026-12-24
(+08:00, aa025fd2d), before the first pilot chain. Report:
`analysis/q_report_q1_20261224_162816.md` (`analysis/q_report.py`), as first
printed, by the program as the note of 2026-12-25 above left it (b917c34).
Figures the report does not print are `analysis/q_more.py`'s
(`analysis/q_more_q1_20261224_162816.md`), written after the report was
printed; none of them is registered, nothing is judged on them, and what they
give is marked (unregistered).

Two pilot chains ran. The first, from 14:00:35, found the host not quiet at
each of its 30 checks, a shell running a wait loop, and started no pilot
(`dir=none`). The chain log does not name the shell; by the chain scripts'
headers and the raw records' commit it was the shell of the session that
launched it: that chain was started as a systemd unit, so that shell was not
among the processes the driver was started from, which `bench/quiet_host.py`
leaves out. That is read as no pilot run, so no dated note preceded the
second, from 14:33:06 on the same commit, which wrote the pilot named above;
it passed. The chain scripts and their logs are in `results/chain_q_20261224`.

**Requests and crashes.** 6,400 of 6,400 requests counted: eight arms, eight
blocks, 100 prompts, every arm-run at its first attempt, so both retry rounds
had nothing to send. No server crashed and nothing hung. 512 responses reached
the cap of 2,048 tokens and 5,888 stopped. Requests not counted for their
sampling: 0; out of KN1: 0; collapses by Phase P's detector: 0, so G and the
setting were not computed again. The run's `kernel.log` reads `-- No entries
--`. Before and after each arm-run nvidia-smi read a power limit and an
enforced limit of 420 W (unregistered).

**Known negatives.** All hold. KN1: 0 of 700 judged pairs of arm and prompt
differ (arm 8's 100, described, also 0). KN2: arm 2 against arm 1, 1.0006
(0.9992 to 1.0020). KN3: arm 8's texts equal Phase N's at 100 of 100 judged
prompts.

**G** (99 %), each arm against no speculation: depth 1, greedy, 1.3111 (1.2911
to 1.3314); depth 2, greedy, 1.4257 (1.3830 to 1.4697); depth 3, greedy,
1.4095 (1.3501 to 1.4715); depth 2, probabilistic, 1.4462 (1.4075 to 1.4860);
depth 3, probabilistic, 1.4356 (1.3819 to 1.4913): each faster and eligible.

**R** (one-sided t against ln(1/0.98), Holm at 0.025), each against depth 2
with greedy drafts: depth 1, greedy, 0.9196 (p 1); depth 3, greedy, 0.9886 (p
1); depth 2, probabilistic, 1.0144 (p 0.8763); depth 3, probabilistic, 1.0069
(p 0.9849): none shown more than 2 % faster.

**D** (97.5 %), probabilistic against greedy drafts at the same depth: D1,
depth 2, 1.0144 (1.0027 to 1.0262), faster; D2, depth 3, 1.0185 (1.0056 to
1.0315), faster.

**Decision.** For requests at the file's default sampling, one at a time,
thinking on, on prompts of Phase H's kind: depth 2 with greedy drafts stays,
no other arm being shown more than 2 % faster.

**Predictions.** Every scored one was correct: KN1, KN2, KN3, and G1 to G5 in
their ranges and as more than 1 % faster. No setting and no D direction was
predicted. The ranges came from the probe, whose task prompts are all among
the run's 100 and whose timing part sent 20 of them, so they are partly
in-sample.

**Described.** Arm 2's text differs from arm 1's in 800 of 800 pairs. Arm 8's
decode rate over Phase N's depth-2 arm's: 1.0010 over 100 prompts, across two
sessions, with no interval.

**After the report** (unregistered). Every MTP arm was faster than no
speculation at every one of the 100 prompts; depth 2's gain ran from 1.126 to
1.739 (median 1.423), by kind of prompt from 1.2342 (creative writing) to
1.6518 (math), and the correlation over prompts of the log of that gain with
the accepted share of drafted tokens was 0.9964. Counted with each request's
prompt time, the five gains per prompt are 1.2875, 1.3918, 1.3733, 1.4088 and
1.3991; all tokens over all decode time, 1.2732, 1.3422, 1.2951, 1.3771 and
1.3408; and all tokens over all prompt and decode time, 1.2635, 1.3298,
1.2842, 1.3636 and 1.3282 (depths 1, 2 and 3 with greedy drafts, then 2 and 3
probabilistic). Weighted by tokens, against depth 2 with greedy drafts, as R
compares, the others ran at 0.9486 (depth 1), 0.9649 (depth 3), 1.0260 (depth
2, probabilistic) and 0.9989 (depth 3, probabilistic): one point estimate
above 1.02, with no interval and no registered test (probabilistic over greedy
drafts at the same depth, weighted the same way: 1.0260 at depth 2, 1.0353 at
depth 3); R was registered and read on the per-prompt figure, on which no arm
was shown more than 2 % faster. Median prompt time was 93.4 ms without
speculation and 101.4 to 102.8 ms with MTP (median prompt 74 tokens), and
every MTP arm's mean prompt time was higher at all 100 prompts. Those times
include llama-server's context checkpoints, on by default: each request copied
the recurrent state to host memory two or three times (63 MiB a copy without
speculation, 66 to 70 with MTP). At depth 2 the file's temperature ran at
0.9747 of the rate at temperature 0 (arm 8, the same run), over different
responses (drafted tokens accepted 0.569 and 0.604).

**Responses and limits.** Of the 6,400 responses, 512 reached the 2,048-token
cap, and 176 of those gave no answer, all their tokens thinking
(unregistered). MTP's text was no speculation's in every block at 2, 1 and 1
of the 100 prompts with greedy drafts of depth 1, 2 and 3, and at 0 and 0 with
probabilistic ones of depth 2 and 3 (unregistered), so the rates compare
different responses; their median lengths were 598.5 to 659.5 tokens against
688.5 without speculation and 626 without it at seed 43 (unregistered), and
none was graded. As registered, arms 1 and 3 to 7 send seed 42 with every
prompt, so their blocks repeat the same draws, and the intervals cover timing
and prompts, not another seed. Every prompt follows the same one in every
block, so every MTP arm's accepted drafts and rate, and any arm's text that
depends on its predecessor, are for the file's order. The probe's test of that
effect of a predecessor was uninformative by the rule written before it ran
(its known positive failed); the registration above gives its readings beside
that rule.

**The card** (unregistered). While requests ran, the software power cap held
in 31.6 % of telemetry samples at depth 3 with greedy drafts and 29.7 % with
probabilistic ones, and in 1.9 to 9.6 % in the other six arms; the core stayed
at or below 83 °C. nvidia-smi's software thermal slowdown flag stood in 2
samples while requests ran, one in each arm without speculation, at core
temperatures of 74 and 76 °C, and in 16 samples of the whole telemetry; no
other slowdown flag stood. So depth 3's figures are of a card at its 420 W
limit part of the time. Within depth 3, 3 of each arm's 8 arm-runs had the
flag in over half of their samples while requests ran. Paired by prompt and
averaged over the 100, their rates differed from the same arm's others by
-0.003 % (greedy drafts) and +0.138 % (probabilistic), and every depth-3
arm-run's mean graphics clock was 1919.8 to 1920.5 MHz, so this does not
measure what the cap costs. In the last telemetry sample before the first
request of the first arm-run (no speculation with seed 42) the core read 48
°C, against 66 to 76 °C before those of the other 63; its first ten prompts
ran 1.00 % faster than in the same arm's other blocks, its 100 prompts 0.17 %.
telemetry.csv records no power limit and no memory clock. No memory
temperature was read: all 128 readings the run tried failed, as did every
reading in each of the 16 llama-server runs.

**Heat across the phases** (unregistered). Read after Phase Q's report from
every llama-server run's telemetry. In all 16 llama-server runs, nvidia-smi's
software thermal slowdown flag stood in telemetry samples, and its hardware
thermal slowdown flag in 4 samples of Phases D2, E and P, all while requests
ran and with no drop in the SM clock sampled there. Counting the requests the
records hold (requests a crash cut off are not among them), the software flag
stood while they ran in 3 samples of Phase A's run, 14 of D1's, 7 of E's, 10
of F's, 5 of G's, 31 of J's, 183 of M's, 209 of N's (178 of them in Qwen3.6's
arms), 10 of P's and 2 of Q's, and in none of A2's, D2's, D3's, H's, I's and
K's. Samples under either flag were at most 3.9 % of an arm's samples while
those requests ran; in each arm their mean SM clock was no more than 1.5 %
below that of its other samples, and single ones up to 3.1 % below. The
software flag also stood in 35 samples between a crashed arm-run's last
answered request and its Xid, in Phases A to F (A 5, A2 4, D1 5, D2 3, D3 4, E
2 and F 12). Which temperature raised either flag was not recorded
(unregistered).

**Activity on the host.** Read from the sessions' logs and the journal before
the first report, and written to `ACTIVITY.txt`: between env.txt's date and
`RUN_COMPLETE` the starting session made 2 tool calls, both reading the
chain's log, no subagent ran, and the operator sent 2 messages, which it
answered; no breach. Before the window it made 5 reading calls, ending at
16:40:14. The journal in the window shows 7 SSH logins of the operator's
account from one source, each disconnected (21:18:32, 21:48:32, 22:41:04,
02:37:04, 02:43:06, 03:35:27, 03:35:37), what ran in them not recorded; the
system jobs apt-daily (19:10:13), systemd-tmpfiles-clean (19:14:41),
dpkg-db-backup (00:00:26) and man-db (02:35:02); and 128 sudo commands, all
the runner's VRAM temperature reading. It shows no failed login, out-of-memory
kill, NVRM or Xid line, segmentation fault, suspend or thermal message.
`HOST_ACTIVITY.txt` found no waiting, following or looping process outside the
driver's tree at the end of the run.

**Deviations from Phase Q's registration.** None in how the run was made. The
report's program was changed before its first report, as the note of
2026-12-25 above says.

## Phase R: the settings for thinking off and for requests in flight, at stock clocks on Phase N's build

Registered before any Phase R run or load pilot: none had taken place when this was first committed. Every planning figure below is printed by `analysis/r_predictions.py` from committed records, its output is `analysis/r_predictions_output.md`, and `python3 analysis/r_predictions.py --section` prints this section whole. The harness is written after this text; what it must do is listed under "What the harness must do". Any later revision is listed at the end of this section with what had run by then.

**Why.** The README keeps the old file at depth 1 for thinking off and for requests in flight, a setting that no comparison with thinking off or with requests in flight chose. The depth comes from Phases A, A2 and E, run on a274a3948 with clock offsets, thinking on and one request at a time; the file from Phase M, which showed the new head slower at depth 1, again with thinking on and one request at a time; Phase D2 ran thinking off and judged no depth against another; and Phase D3 ran depth 1 only at one and eight requests in flight, where at eight both MTP arms crashed in three blocks each. At stock clocks, with thinking on and one request at a time, Phases H, I and M found depth 2 ahead of depth 1 on Phase H's prompts, Phase M's old file at depth 1 running at 0.9079 of the new file at depth 2 and Phase I's new file at depth 1 at 0.8941 of its depth 2, and Phase J moved requests of 65,536 tokens or more from depth 1 to depth 2. Phase P measured the new file at depth 2 with thinking off and in flight and ran neither file at depth 1. No comparison with thinking off or with two or four requests in flight has kept depth 1: it stays by Phase A's preference for the smaller depth.

**Questions.** At each of three conditions (thinking off with one request in flight; thinking on with two in flight; thinking on with four), on Phase N's build and argv at stock clocks and 420 W, on Phase H's 100 prompts with responses of up to 2,048 tokens, streamed, at temperature 0:

- C: is the old file at depth 1 more than 2 % slower than the new file at depth 2?
- D: is the new file at depth 1 more than 2 % slower than at depth 2?
- W: is the new file at depth 1 no more than 2 % slower than the old file at depth 1?
- E: which of the MTP arms is faster than no speculation, and by more than 1 %?

**The build, the files and the server.** Upstream llama.cpp at 4897f076248f6198d9d1f0679f5c2219156f9aa8, Phase N's, with its build record `docs/builds/4897f0762-upstream.PROVENANCE.txt` (sha256 `2674f0d7b44dbaf58757d7f196173618cb3c27bed2e227acb30935f27f4196cf`) and Phase N's checks of it. Two files of `unsloth/Qwen4-35B-A3B-GGUF`, each in two splits: the old one (`models/UD-IQ4_XS/`, revision 85a51187d937d87d799be9a10fa30732ee31432c, first split sha256 `513d029c8c267ee07c9d6742dd9958629bb73d4046604524ce3a6734b813120c`, 20,516,282,464 bytes) and the new one (`models/UD-IQ4_XS-mtp1207/`, revision 9bf175881f7277a5721b020e78d42b0983b07cb1, first split sha256 `9ac1d6d207656af457571f7acd06896f0af1a71c40cd14ea1c99d2c1d2bd1832`, 20,516,282,464 bytes), with one second split, sha256 `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4`, 11,520,258,240 bytes. The files differ in the MTP layer alone and their chat templates are the same bytes. Every arm runs Phase N's argv for its Qwen4 arm with `-c 16384` and `--parallel 1` at one request in flight; an arm at N in flight adds `--parallel N -cb` and runs `-c` at N times 16384, so every slot keeps 16,384 tokens, as in Phase P. No arm passes `-kvu` or `--kv-unified-per-slot`. A depth-1 arm is Phase N's depth-2 argv with `--spec-draft-n-max 1 --spec-draft-n-min 1`, Phase I's depth-1 form. An old-file arm differs from its new-file twin in `-m` alone.

**Arms.** Twelve, in one invocation of the driver, four for each condition. Six of them are Phase P's arms by name:

1. `baseline-u4897f07-mtp1207-think0`: new file, no speculation, thinking off, one request at a time
2. `spec-mtpe-n1-u4897f07-think0`: old file, depth 1, thinking off, one request at a time
3. `spec-mtpe-n1-u4897f07-mtp1207-think0`: new file, depth 1, thinking off, one request at a time
4. `spec-mtpe-n2-u4897f07-mtp1207-think0`: new file, depth 2, thinking off, one request at a time
5. `baseline-u4897f07-mtp1207-c2`: new file, no speculation, thinking on, two requests in flight
6. `spec-mtpe-n1-u4897f07-c2`: old file, depth 1, thinking on, two requests in flight
7. `spec-mtpe-n1-u4897f07-mtp1207-c2`: new file, depth 1, thinking on, two requests in flight
8. `spec-mtpe-n2-u4897f07-mtp1207-c2`: new file, depth 2, thinking on, two requests in flight
9. `baseline-u4897f07-mtp1207-c4`: new file, no speculation, thinking on, four requests in flight
10. `spec-mtpe-n1-u4897f07-c4`: old file, depth 1, thinking on, four requests in flight
11. `spec-mtpe-n1-u4897f07-mtp1207-c4`: new file, depth 1, thinking on, four requests in flight
12. `spec-mtpe-n2-u4897f07-mtp1207-c4`: new file, depth 2, thinking on, four requests in flight

**Schedule.** Three 4 x 4 Williams squares, one for each condition, each run twice, so eight sub-blocks of four arms for each condition, interleaved in super-blocks of one sub-block a condition. The rows are the runner's `williams_square` over each condition's arms in the order listed above, shuffled with one `random.Random(20261231)` drawn in the order off, c2, c4, then the second pass; super-block s holds (off, c2, c4) rotated left by s mod 3. `analysis/r_predictions_output.md` lists the sub-blocks. Within a condition each arm takes each position 2 times and each ordered pair of arms is adjacent 2 times inside its sub-blocks. Each condition is first, second and third in its super-block this many times: off 3, 2, 3; c2 3, 3, 2; c4 2, 3, 3. No square balances the 23 boundaries between sub-blocks, all of which follow a sub-block of another condition; the report describes, for each sub-block, the arm that ran before its first. A comparison's block is the sub-block, and every judged comparison is within one condition.

**Requests.** Phase P's: each prompt once an arm-run, in the file's order, temperature 0, `cache_prompt` false, streamed; thinking off by `chat_template_kwargs {"enable_thinking": false}` in a `-think0` arm; at N in flight N client workers draw from one queue, worker w naming slot w in every request, and the warm-up is N requests at once.

**Rules.** Phase P's "Rules" and "Requests in flight" apply, with Phase I's crash classes, rule and retry rounds as Phase P changed them (a crashed arm-run is run again whole, once for an MTP arm and up to twice for a baseline), each MTP arm tested against its own condition's baseline, with these changes. A block is a sub-block. A prompt is left out of every thinking-off comparison if any counted request for it in a thinking-off arm fails Phase A's 32-token or ending rule, or returns reasoning text; each comparison needs, for each prompt kept, 5 of the 8 sub-blocks in which every request it uses counted; with more than 15 of the 100 prompts left out or short, it is not judged (Phase P's cap was 10; it left 8 prompts out, each because both thinking-off arms answered it in fewer than 32 tokens in every block, which is likely a property of those prompts, and this phase reads four thinking-off arms where Phase P read two). Comparisons in flight count every request and are judged with at least 4 sub-blocks counted for both arms. An arm failing the crash rule is not judged, nor any comparison that uses it. An arm-run whose client never had its level's number in flight, or whose server log's per-slot counts differ from its records', does not count, as in Phase P. A request unanswered within 120 s while its server lives is a hang.

**Collapse.** A response collapses by the repeat rule when, in its last 512 tokens (the last `len(text) x 512 / predicted_n` characters of reasoning and answer joined, as Phase P read them), a unit of u characters, u from 1 to 64, stands there in at least ceil(256 / u) whole consecutive copies, and by the acceptance rule, at depth 2 and above alone, when at least 0.95 of at least 256 tokens drafted in the whole response were accepted. This replaces Phase P's "Collapse". The limit of 64 characters comes from a search run after Phase P's results (Phase P registered 16), and P's loops show only that the code finds what that search found; the synthetic strings the output lists, drawn with a fixed seed, pin the code at the threshold and one copy below it. The acceptance rule does not apply at depth 1, where a draft is one token and acceptance near 1 is what a predictable answer gives: in Phase M's records it fires on 40 of 1,000 requests of the old file's depth-1 arm and 20 of 1,000 requests of the new file's depth-1 arm, all on prompts of kind code, none of which the repeat rule also catches. There is no exemption. At one in flight a collapse is listed and removes nothing; the known negative covers that level. At two and four in flight a counted collapse, one in an MTP arm, removes that arm-run's sub-block only from the comparisons that involve that arm; a baseline's collapses are described and never removed. A verdict is taken with them removed, so the sub-blocks a comparison needs are those left; the report gives each comparison with and without the removed sub-blocks, and beside each condition's decision the report prints each of its arms' counted and listed collapses, by rule, and the sub-blocks each comparison lost.

**Known negative.** Over the four thinking-off arms, each at one in flight: a pair of arm and prompt is judged with at least 5 of 8 sub-blocks in which its request counted, and differs when its texts are not all the same. An arm with more than 10 prompts not judged cannot be judged: it is left out of the known negative, and it and the comparisons that use it are not judged, as in Phase Q's KN1. An arm that fails the crash rule stays in it if it can be judged. The known negative holds when at most 1 % of the judged pairs, pooled over the arms that can be judged, differ; a failure, or no arm that can be judged, withholds every verdict. A retried arm-run enters it like any other: with no request resumed it has one server, the same warm-up and the prompts in the same order. At two and four in flight the text need not repeat: the share of prompts whose text is the same in every block is described.

**Rates and estimates.** Thinking off, Phase P's family T estimator, Phase H's: each request's `predicted_n / predicted_ms`, the log ratio of two arms' requests for a prompt in one sub-block, averaged over sub-blocks and then over prompts, with Phase A's prompt and block terms and Welch-Satterthwaite degrees of freedom. Two and four in flight, Phase P's family F estimator: the arm-run is the unit, its measure the rate while the server is full (`analysis/d_report.py`, `full_load_window`), and the estimate the mean over sub-blocks of the log ratio of two arms' rates, with a t interval on sub-blocks - 1 degrees of freedom; C, D and W compare two MTP arms directly, never through the baseline.

**Families.** Bonferroni within each, none across them. E: each of the nine MTP arms against its condition's baseline at 99.44 % two-sided; faster when the interval lies above 1, eligible when its lower end is above 1.01. C, D and W, three comparisons each, one a condition, with m = 3 fixed, so a comparison not judged stays in the count; each at 98.33 % one-sided (the ends of the two-sided 96.67 % interval). C: old file depth 1 over new file depth 2, shown more than 2 % slower when the upper end lies below 0.98. D: new file depth 1 over new file depth 2, the same rule. W: new file depth 1 over old file depth 1, shown not more than 2 % slower when the lower end lies above 0.98. W is read only where C does not show the old file more than 2 % slower. D is read where C does, and, where C does not, only where the decision turns on it.

**Decision.** For each condition, if the known negative holds:

- where C shows the old file at depth 1 more than 2 % slower: the new file at depth 1 if D is judged and does not show it more than 2 % slower than depth 2, and it is eligible; else the new file at depth 2 if eligible; else the new file at depth 1 if eligible; else the old file at depth 1 if eligible; else no speculation;
- otherwise: the new file at depth 1 if W shows it not more than 2 % slower, D does not show it more than 2 % slower than depth 2, and it is eligible; else the old file at depth 1 if eligible; else the new file at depth 1 if D is judged and does not show it more than 2 % slower than depth 2, and it is eligible; else the new file at depth 2 if eligible; else the new file at depth 1 if eligible; else no speculation.

Where the new file at depth 1 is chosen, that does not show it within 2 % of depth 2: D can only show it more than 2 % slower, and the README says so. C or W, when not judged or with an arm that fails the crash rule, reads as not shown; D, in the same two cases, reads as not judged, so the two places that need it judged do not take the new file at depth 1, and it does not block W's switch of file. An arm not judged or failing the crash rule is not eligible. There is no decision at a condition where the old file at depth 1 is not judged against no speculation for want of sub-blocks or prompts, or where no arm is eligible and some MTP arm's comparison with no speculation is not judged for that want, and none at any condition when no verdicts are computed or the known negative fails or is not judged. An arm the known negative leaves out counts as not judged for that want; an arm that fails the crash rule never does. With no decision the old file at depth 1 stays there, also where its own collapses left it unjudged, and the README says the setting was not decided there; where it fails the crash rule, requests run without speculation until a registered rerun (the report prints the rule's outcome for every run, one without verdicts included, and with no verdicts or a known negative that fails or is not judged any committed run of the phase counts). The README's settings for thinking off and for two and four requests in flight take the outcome, for temperature 0, prompts of Phase H's kind and responses of up to 2,048 tokens, and it says so. If every condition ends on the new file, no setting needs the old file; it stays on disk either way. For numbers in flight other than one, two and four the README makes no recommendation and says that this phase did not measure them (Phase D3 ran eight in flight with the old file on a274a3948 with clock offsets, where MTP crashed and has no ratio), nor thinking off above one request in flight.

**Error rates.** At a condition C, D and W can each err in the direction its rule tests, and E over its three arms: at the nominal levels, at most 5.83 % a condition and 17.5 % over the three, by the union bound, which holds whether or not a comparison is read; no tighter bound is claimed. Given that a comparison is read, its rate differs from the nominal one. Simulated with the tested ratio exactly 0.98, from Phase M's and Phase I's per-prompt and per-block variances, thinking off: where C shows the old file more than 2 % slower, D's rate depends on the true ratio of the old file at depth 1 to the new at depth 2, which is not known. At 0.96 it is 2.41 % with stand-in M and 1.98 % with stand-in I (C shows so in 0.714 and 0.795 of draws); it rises as that ratio nears 0.98, where it is 73.59 % and 71.89 %, but C shows so there in only 0.018 and 0.016 of draws. At none of the simulated true ratios and under neither stand-in is D read and wrong in more than 1.72 % of all draws, and where C does not show so, W's rate is at most 1.75 % and, where the decision turns on D, D's at most 2.73 %. In flight D's rate where C shows the old file slower rises with the correlation of the two depth-1 arms' noise, which no record gives, so none is registered for it and the union bound is what holds.

**Where the kernels change.** Read in the build at 4897f076 and in `docs/weights/p_rows.json`; described, not tested. Nominal widths: a verification batch carries depth + 1 tokens a sequence, the catch-up as many, a draft step one a sequence; prompt processing mixed into a batch and stopped or nearly full slots change them. Quantised products that leave MMVQ:

| in flight | arm | decode or verification (target) | catch-up | draft |
|---|---|---|---|---|
| 1 | no speculation | width 1: nothing | - | - |
| 1 | depth 1 | width 2: nothing | nothing | width 1: nothing |
| 1 | depth 2 | width 3: 30 Q5_K | 9 Q5_K | width 1: nothing |
| 2 | no speculation | width 2: nothing | - | - |
| 2 | depth 1 | width 4: 30 Q5_K and 1 Q6_K | 9 Q5_K | width 2: nothing |
| 2 | depth 2 | width 6: 30 Q5_K, 1 Q6_K and 261 Q8_0 | 9 Q5_K | width 2: nothing |
| 4 | no speculation | width 4: 30 Q5_K and 1 Q6_K | - | - |
| 4 | depth 1 | width 8: 30 Q5_K, 1 Q6_K and 261 Q8_0 | 9 Q5_K | width 4: 10 Q5_K and 1 Q6_K |
| 4 | depth 2 | width 12: 30 Q5_K, 1 Q6_K, 261 Q8_0 and 120 expert tensors | 9 Q5_K and 3 expert tensors | width 4: 10 Q5_K and 1 Q6_K |

The float products, which have their own kernels, whose target-pass kernel differs from no speculation's at the same number in flight:

| in flight | depth 1 | depth 2 |
|---|---|---|
| 1 | 1 BF16 of 2048 rows: MMVF to MMF; 10 BF16 of 512 rows: MMVF to MMF; 1 BF16 of 8192 rows: MMVF to MMF | 1 BF16 of 2048 rows: MMVF to MMF; 10 BF16 of 512 rows: MMVF to MMF; 1 BF16 of 8192 rows: MMVF to MMF |
| 2 | 40 F32 of 1 row: MMVF to cuBLAS; 40 F32 of 256 rows: MMVF to MMF | 10 BF16 of 128 rows: MMVF to MMF; 40 F32 of 1 row: MMVF to cuBLAS; 40 F32 of 256 rows: MMVF to MMF |
| 4 | 10 BF16 of 128 rows: MMVF to MMF | 10 BF16 of 128 rows: MMVF to MMF; 40 F32 of 1 row: cuBLAS to MMVF |

The attention kernels differ too (read in the source, not traced on the card). At one slot, in generation steps, the target's K/V is q8_0 and read through row lists, one query a group, on the vector kernel, without speculation and at depths 1 and 2 alike; the draft head's K/V is f16, on the MMA kernel. At two and four slots there are no row lists and a step's queries are the tokens a sequence in the batch, one without speculation, two at depth 1 and three at depth 2, on kernels that differ between them and with the K/V length. So no contrast here between slot counts, or between an MTP arm and no speculation at any number of slots, isolates speculation from the kernels.

**Upstream issues** (ggml-org/llama.cpp, read on 2026-12-26). #33673 (open since 2026-12-04, no fix merged): an illegal memory access under CUDA with MTP on this architecture, first reported at depth 2 or more with two slots, later with one; two comments report it at depth 1, and a comment of 2026-12-19 reports a crash on an RTX 3090 with one slot at depth 2 in `flash_attn_ext_f16<256,256,1,8>` reading K/V row lists with f16 K/V, an instance the draft head here, whose K/V is f16, also takes, through row lists at one slot. Phase P ran depth 2 with one, two and four slots without a crash, which does not show it absent. #35474 (opened 2026-12-22): with MTP on this architecture, the request after one that generated no tokens, or very few, can abort the server (after one of more than about 100 it did not); reported on a later build with another model. Any request after a short response may be exposed (in Phase P's depth-2 thinking-off arm 232 of its 800 responses had 100 tokens or fewer, each followed by another request of its arm-run), and no MTP arm-run of Phases N, P and Q, on this build, crashed. #34210 (open): a request's first draft can depend on the previous request; its fix (#34213) is not merged. #34920 (open): Qwen4 collapsing into a repeated character under `-np 4 -kvu`; this phase passes no `-kvu`. #34922 (open): one slot's decode stalls while another prefills a long prompt, part of what an in-flight rate measures. A crash from any of them is classed by the rules above.

**No verdicts.** `analysis/r_report.py` computes none from a run that Phase N's paragraph "No verdict is computed from a run" would refuse, read with this phase's arms and files and its known-negative clause aside; or without a load pilot that passed at the run's commit, or at an ancestor that differs from it in this file alone, with no tracked file modified; without the clock offsets zeroed for the run and restored after it; without the kernel log read; without a record of every arm-run of the schedule; with a stop marker; without `ACTIVITY.txt`, below; or where one reason keeps half or more of the schedule's first answered attempts, a baseline's among them, from counting.

**Stopped runs and reruns.** The driver stops a run on a hang, a measured request about to reach a server with no completed warm-up, a failed zeroed check or a cause Phase D's "Stopped runs" names, its one-reason rule read per request, as "No verdicts" states it; a server that fails to load in a run is a crash, classed and retried like any other. A run that stops, or completes and gets no verdicts for a reason under "No verdicts" other than a missing `ACTIVITY.txt`, is committed with its cause and run once more from the start with the same seed, after a dated note of the cause; if that run gets no verdicts either, the phase reports none. The run judged is the first that completes with nothing under "No verdicts", whatever its verdicts are. But a completed run with no breach of the activity rule, whose known negative failed or could not be judged, is not run again under this text unless its build, files, prompts, design or manifest settings were not the registered ones. A run with a breach of the activity rule, whatever else stopped it or withheld its verdicts, is run again only if no tool call or background task of the breach read a file of the run's directory other than the chain's log, one whose reads the logs cannot rule out counting as having read one; otherwise it is reported with its reason and not run again under this text. A run the operator or the agent stops, by a signal it sends or a command that ends it, meant to or not, is reported with its reason and not run again under this text; a stop from anything else, a lost terminal or a reboot that no signal or command of theirs caused among them, is run again as above. There is one rerun in all. A fault is a place where `analysis/r_report.py` does not do what this section says. It is fixed, every committed run of the phase is read again, which run is judged follows from that reading by the rules above, and the report as first printed is committed beside the new one, with a dated note. A fault is no reason to run again: once `analysis/r_report.py` has printed verdicts for a run, no further run is made, and if the fixed report finds no run to judge, the phase reports none.

**Activity during the run.** From `env.txt`'s date to `RUN_COMPLETE`, or, for a run that ends without it, to the driver's exit, no Claude Code session on the host, subagents included, makes a tool call but the starting session's reading of the chain's log (the log of the script that starts the driver), and none of their background tasks runs but the one that started the run. Before `analysis/r_report.py` first prints a run's report (the driver's `--retries` calls aside), and before any rerun, the session logs and the journal are read for this rule and for what stopped the run, and what they show is written to `ACTIVITY.txt` in the run's directory, a breach to `STOPPED.txt` too; no later reading of the logs or the journal changes which run is judged. SSH logins, system jobs and other activity found then are listed with the results.

**Scoring.** Each verdict, direction, range and setting in the numbered list is scored on its own. A range holds when the comparison's estimate, rounded half up to two decimals, lies within it, ends included; a direction holds when the verdict is it, whether or not the decision reads it; a setting holds when the condition's decision is it. The first prediction holds or fails as the known negative does, and is not scored when it is not judged or the run's build, files, prompts, design or manifest settings are not the registered ones. No other is scored when no verdicts are computed or the known negative fails or is not judged; nor a verdict, direction or range when its comparison is not judged or uses an arm failing the crash rule; nor a setting when there is no decision at its condition, or when the arm it names fails the crash rule or is not judged against no speculation.

**Predictions.** From `analysis/r_predictions.py`, a derivation and not evidence; the numbered list below is printed there word for word. Each range is exp(ln g +- (1.96 sqrt(se_standin^2 + se_run^2) + s)), spanning every stand-in and every variance stand-in the output lists, with s added linearly: 0.0044 for a replication of P on this build (the session allowance, N against P), plus ln 1.01665 = 0.0165 (I against N at depth 2) for a stand-in from the #33778 build. A direction or a setting is predicted only where the same outcome has probability at least 0.8 at both ends of every range and under each variance stand-in. The stand-ins measured with thinking on stand in for thinking off, with no adjustment for Phase P's finding that MTP gained more there. The step model for depth 1 in flight (acceptance by position from Phase P, step cost from Phase D3, on another build) is validated by no run: at one in flight it gives new d1 / new d2 0.9129 against 0.8941 (I) and 0.8962 (M), an error about as large as the margin C and D test, and no range adds one for it.

1. The known negative holds over the thinking-off arms it can judge. (P's thinking-off arms: 0 of 200 pairs of arm and prompt differed over 8 blocks; Phase H's #33778 depth-1 arm on the old file, which ran with thinking on: 0 of 100 over 6. The old file has not run on this build.)
2. Family E: every one of the nine MTP arms is faster than no speculation at its condition (depth 1 at c2 and c4 rests on the step model alone: no run measured it); the new file at depth 2 over no speculation rounds to 1.45 to 1.56 at off; 1.22 to 1.23 at c2; 1.18 to 1.20 at c4 (replications of P's T1, F1 and F2).
3. C at thinking off, the old file at depth 1 against the new at depth 2: shown more than 2 % slower, its estimate rounded to two decimals within 0.87 to 0.95.
4. D at thinking off, the new file at depth 1 against depth 2: shown more than 2 % slower.
5. C at c2: not predicted; D at c2: not predicted; C at c4: not predicted; D at c4: not predicted.
6. W at off: not predicted; W at c2: not predicted; W at c4: not predicted (W is read only where C does not move).
7. The setting: off: new file, depth 2; c2: not predicted; c4: not predicted.

**Size and precision.** Thinking off, with each stand-in scaled to 92 prompts and 8 sub-blocks, the upper end lies above the estimate by 1.65 % for C, 1.44 % and 1.63 % for D, and W's lower end below it by 0.42 %; the probability that C shows more than 2 % slower is 0.714 at a true ratio of 0.960 and 0.211 at 0.970. In flight, at 8 sub-blocks, the distance is 0.33 % at two and 0.51 % at four (0.47 % and 0.72 % if each MTP arm is as noisy as Phase P's ratio of an MTP arm to its baseline). The output lists the powers over a grid of true ratios.

**Cost.** From Phase P's, I's and M's arm-run times, the sub-blocks take 6.94 h with depth 1 timed at 1.108 times depth 2's (Phase I), and 7.42 h if it took as long as no speculation. The cascade fixed before this registration runs twelve arms if the first is at most 8.0 h, which it is, and revises the design otherwise. With two preflights of Phase Q's lengths, the latest (104.3 and 104.9 min), and 20 min of pilot, the pilot chain's start to the last answer is 10.8 h; the suite has grown since, so the preflights will run longer. An overrun runs to completion.

**Load pilot.** Before the run, `D_PILOT=load-r1`, with the offsets at 0, starts each of the twelve arms once with the run's argv and request bodies, warms it up and sends the first two prompts, and each MTP arm at two and four in flight 20 further prompts, those Phase P's pilot sent, for crashes only. A check then confirms Phase P's load-pilot checks for every arm (the thinking-off render and the absence of reasoning text in the `-think0` arms; N slots of 16,384 tokens, no unified cache, N requests in flight and slot counts that match the log in the in-flight arms; the kernel log read; peak memory at least 512 MiB under the 24,123 MiB CUDA reports) with these changes. Each old-file arm's log names the old file, and each depth-1 arm's logged `n_max` is 1. Over its first two prompts each MTP arm accepts at least its floor, 0.5 times the same file's and depth's acceptance over the same prompts in runs with thinking on: 0.360 for the old file at depth 1 (Phase H's #33778 arm), 0.341 for the new file at depth 1 (Phase I's) and 0.256 for the new file at depth 2 (Phase P's floor). A collapse in the pilot is listed and does not fail it: the run handles collapses by its own rule. It keeps counts, the checks' outcomes and each request's `prompt_ms`, and no other timing of a request. A failed check that is a fault of the harness, the build or the files is repaired and the pilot run again. Any other failed check, an acceptance floor or the memory margin among them, allows one more pilot after a dated note of its cause; a second such failure means this phase does not run as registered. But a crash or a hang is not retried past, and here a server that does not start counts as a crash at any number of slots: this phase then does not run as registered, and a dated revision is registered before any Phase R data.

**Described, not judged.** The new file's depth-2 gain at each condition beside Phase P's; old file against new file at depth 1, and new file depth 1 against depth 2, where no rule reads them; each MTP arm's gain over no speculation; acceptance by draft position; tokens a step and step cost at one in flight; each request's own decode rate at two and four in flight; the share of the arm-run the full-load window covers and the tokens interpolated at its end; requests per slot; peak memory; clocks and power in decode windows, each telemetry sample once an arm-run; the VRAM temperature before each arm-run where the sensor can be read (no earlier record holds a reading), by arm and by the preceding sub-block; the kernels above; crashes by arm, class and server instance; every Xid line; the share of identical texts in W's pairs; and Phase N's grading of GSM8K and HumanEval for all twelve arms.

**What the harness must do.** Beyond what Phase P's and Phase Q's harness does:

- `D_RUN=r1` and `D_PILOT=load-r1` in `bench/run_d.sh`; the twelve arms; the schedule of sub-blocks above, checked against `analysis/r_predictions_output.md`, with each record's block index its sub-block and the arm-run before each sub-block's first recorded.
- A branch of the runner's and the driver's checks for this phase: the old file as `MODEL_TARGET` and the new one as `BENCH_ALT_MODEL`, which the `-mtp1207` arms load, each checked against its sha256 and size before the pilot and the run, and the second split one file under both; each refusal it replaces (Phase P's, that the target equal the alternative and that every arm be Phase N's Qwen4 arm, and Phase I's, which every streamed run meets, that every streamed model arm load the new file) replaced by this phase's own, with a mutation for each.
- A guard that no thinking-on arm runs at one request in flight.
- The crash rule computed and printed for every run, one without verdicts included.
- The known negative's arm that cannot be judged: left out of it, with its comparisons not judged, and counted by `decision` as lacking data.
- The collapse detector and its effect as "Collapse" states them, with the synthetic checks as tests.
- The families and the decision as functions in `analysis/r_predictions.py` (`family_e`, `family_c`, `family_d`, `family_w`, `no_decision`, `decision`), imported by `analysis/r_report.py`, whose committed report is byte for byte its output from the run's directory.
- Tests that loop over all twelve arms, and each new guard with a mutation in `tests/mutate.py` that the suite kills.

**Not in this phase.** Thinking on at numbers in flight other than two and four; thinking off above one request in flight; depth 3; the old file at depth 2; sampling at a temperature other than 0; long prompts, and prompts other than Phase H's; responses past 2,048 tokens; the power limit; the clock offsets; Qwen3.6; the quality of the text beyond the described grading.

### 2026-12-27: a start check of the earlier file

The earlier file had not run on 4897f076248f, and in a run a server that fails
to load is a crash. So after this section was committed, and before any Phase R
run or load pilot, one server was started as the arm
`spec-mtpe-n1-u4897f07-c4` starts it, with the registered argv and Phase P's
recorded environment, changed to take the earlier file and to set
`BENCH_R_RUN=on`. The clock offsets were zeroed for the check and restored
after it. It was sent one prompt outside the study, and no speed was kept.

The server loaded the earlier file with 4 slots of 16,384 tokens and no unified
cache, and created the MTP draft context. The request completed with 53 tokens
drafted and 42 accepted. The highest sampled GPU memory was 21,333 MiB. The
server stopped cleanly and the kernel logged no Xid. The `tokenizer.` and
`qwen4` header keys of the two files' first splits, the chat template among
them, are identical.

### Phase R results, 2026-12-27

Run `results/r1_20261227_091754`, on main at a9f1aaa6d, after the load pilot
`results/pilot/rload_20261227_065029` on a60fd156f, an ancestor of it, which
the driver's control accepted (`r_control_check.txt`). The registration's last
change merged at 09:14:45, the driver started at 09:17:54, wrote env.txt at
11:24:04 after its preflight, and `RUN_COMPLETE` at 18:16:47, all on
2026-12-27 (+08:00). Report: `analysis/r_report_r1_20261227_091754.md`
(`analysis/r_report.py`), as first printed. The host's name is replaced by
`<host>` in eight record files (`HOSTNAME.txt` in the run's directory); the
report is the same bytes before and after.

**Requests and crashes.** 9,600 of 9,600 requests counted, no arm-run was run
again, no server crashed and the kernel log holds no Xid line. The known
negative held: 0 of 400 judged pairs of arm and prompt differ between
sub-blocks with thinking off.

**Verdicts.** At all three conditions every MTP arm was faster than no
speculation by more than 1 %, and both files at depth 1 were shown more than 2
% slower than the new file at depth 2. The setting for thinking off and for
two and four requests in flight is the new file at depth 2, for temperature 0,
prompts of Phase H's kind and responses of up to 2,048 tokens; no setting
keeps the old file. All 17 predictions that were made were correct.

| comparison | thinking off, one in flight | two in flight | four in flight |
|---|---|---|---|
| new file depth 2 over no speculation | 1.5053 (1.4538 to 1.5587) | 1.2229 (1.2148 to 1.2311) | 1.1855 (1.1729 to 1.1983) |
| new file depth 1 over no speculation | 1.3493 (1.3260 to 1.3731) | 1.1619 (1.1549 to 1.1690) | 1.1053 (1.0998 to 1.1108) |
| old file depth 1 over no speculation | 1.3616 (1.3399 to 1.3837) | 1.1750 (1.1724 to 1.1776) | 1.1155 (1.1054 to 1.1256) |
| old file depth 1 over new file depth 2 | 0.9045 (0.8897 to 0.9196) | 0.9610 (0.9561 to 0.9659) | 0.9395 (0.9356 to 0.9435) |
| new file depth 1 over new file depth 2 | 0.8964 (0.8824 to 0.9106) | 0.9520 (0.9471 to 0.9569) | 0.9316 (0.9253 to 0.9379) |
| new file depth 1 over old file depth 1 | 0.9910 (0.9866 to 0.9955) | 0.9892 (0.9848 to 0.9937) | 0.9902 (0.9835 to 0.9969) |

Family E's intervals are two-sided 99.44 %; those of C, D and W two-sided
96.67 %, whose ends are the one-sided 98.33 % bounds. W was not read by the
decision. With thinking off the figures are over 92 prompts, 8 left out. In
flight, 8 counted collapses removed sub-blocks: 10 of the 12 comparisons use 5
to 7 of the 8. With the removed sub-blocks kept in, no verdict changes and no
ratio moves by 0.003 or more. Numbers in flight other than one, two and four,
and thinking off with more than one request in flight, were not measured.

**Activity.** `ACTIVITY.txt` records one tool call in the measured window, the
starting session's reading of the chain's log, no subagent, and 3 SSH logins
of the operator's account from 17:55 to 18:04. It found no breach of the
activity rule.

## Phase S: the README's draft depth on prompts no run has used, at stock clocks on Phase N's build

Registered before any Phase S run or load pilot: none had taken place when this was first committed, and no prompt of its file had been sent to a server. Every planning figure below is printed by `analysis/s_predictions.py` from committed records, its output is `analysis/s_predictions_output.md`, and `python3 analysis/s_predictions.py --section` prints this section whole. The harness is written after this text; what it must do is listed under "What the harness must do". Any later revision is listed at the end of this section with what had run by then.

**Why.** The draft depth the README gives for prompts of Phase H's kind was chosen and then measured on Phase H's 100 prompts, which Phases H, M, I, K, N, P, Q and R all ran. No prompt was held out, so none of those runs can say whether the choice holds on others. Phase R ran depths 1 and 2 only: depth 3, llama.cpp's default, has not run with thinking off or with requests in flight.

**Questions.** At each of four conditions (thinking on and thinking off with one request in flight; thinking on with two and with four), on Phase N's build and argv at stock clocks and 420 W, at temperature 0, with the new file and responses of up to 2,048 tokens, on the prompts below:

- E: is each of depths 1, 2 and 3 faster than no speculation, and by more than 1 %?
- L: is depth 1 more than 2 % slower than depth 2?
- U: is depth 2 more than 2 % slower than depth 3?

**The prompts.** `bench/prompts/s_prompts.jsonl` (sha256 `125460a68d13d3c0b14e7e8dce790e525ed0406f81bae3996e8632cfd9b6b4b0`), which `bench/s_prompts.py` chooses by Phase H's rule from Phase H's three pinned sources: the same key and seed, the same rendering and length limit, and where Phase H took the ten eligible items of each of its ten kinds with the lowest keys, Phase S takes the next ten. An item whose text is one of Phase H's, or one already taken, is passed over. There is no seed or sample chosen for this phase. The 100 prompts share no tag and no text with Phase H's, and are sent in key order.

**The build, the file and the server.** As Phase R's: upstream llama.cpp at 4897f076248f6198d9d1f0679f5c2219156f9aa8 with its build record and checks, and Phase N's argv for its Qwen4 arm with `-c 16384` and `--parallel 1` at one request in flight, `--parallel N -cb` and `-c` at N times 16384 at N in flight. The model is the new file of `unsloth/Qwen4-35B-A3B-GGUF` (`models/UD-IQ4_XS-mtp1207/`, revision 9bf175881f7277a5721b020e78d42b0983b07cb1) alone, its splits checked against the sha256 and sizes Phase R registered. A depth-n arm is Phase N's argv with `--spec-draft-n-max n --spec-draft-n-min 1`, greedy drafts, `--spec-draft-p-min 0`.

**Arms.** Sixteen, in one invocation of the driver, four for each condition:

1. `baseline-u4897f07-mtp1207`: no speculation, thinking on, one request at a time
2. `spec-mtpe-n1-u4897f07-mtp1207`: depth 1, thinking on, one request at a time
3. `spec-mtpe-n2-u4897f07-mtp1207`: depth 2, thinking on, one request at a time
4. `spec-mtpe-n3-u4897f07-mtp1207`: depth 3, thinking on, one request at a time
5. `baseline-u4897f07-mtp1207-think0`: no speculation, thinking off, one request at a time
6. `spec-mtpe-n1-u4897f07-mtp1207-think0`: depth 1, thinking off, one request at a time
7. `spec-mtpe-n2-u4897f07-mtp1207-think0`: depth 2, thinking off, one request at a time
8. `spec-mtpe-n3-u4897f07-mtp1207-think0`: depth 3, thinking off, one request at a time
9. `baseline-u4897f07-mtp1207-c2`: no speculation, thinking on, two requests in flight
10. `spec-mtpe-n1-u4897f07-mtp1207-c2`: depth 1, thinking on, two requests in flight
11. `spec-mtpe-n2-u4897f07-mtp1207-c2`: depth 2, thinking on, two requests in flight
12. `spec-mtpe-n3-u4897f07-mtp1207-c2`: depth 3, thinking on, two requests in flight
13. `baseline-u4897f07-mtp1207-c4`: no speculation, thinking on, four requests in flight
14. `spec-mtpe-n1-u4897f07-mtp1207-c4`: depth 1, thinking on, four requests in flight
15. `spec-mtpe-n2-u4897f07-mtp1207-c4`: depth 2, thinking on, four requests in flight
16. `spec-mtpe-n3-u4897f07-mtp1207-c4`: depth 3, thinking on, four requests in flight

**Schedule.** Every condition's arms run in 4 x 4 Williams squares, so within a condition each arm takes each position and follows each other arm equally often: one square (4 sub-blocks) with one request in flight, where the precision is set by the prompts and more repeats barely move it, and two (8 sub-blocks) with two and with four, where the arm-run is the unit of the estimate. The rows are the runner's `williams_square` over each condition's arms in the order listed above, shuffled with one `random.Random(20261232)`, drawn for on, off, c2, c4, then c2 and c4 again. The 24 sub-blocks run in eight super-blocks of three: one in flight (thinking on in the even super-blocks, off in the odd), then two in flight, then four, rotated left by the super-block's number mod 3. `analysis/s_predictions_output.md` lists them. A comparison's block is the sub-block, and every judged comparison is within one condition.

**Requests.** Phase R's, on the prompts above: each prompt once an arm-run, in the file's order, temperature 0, `cache_prompt` false, streamed; thinking off by `chat_template_kwargs {"enable_thinking": false}` in a `-think0` arm; at N in flight N client workers draw from one queue, worker w naming slot w, and the warm-up is N requests at once.

**Rules.** Phase R's "Rules", "Collapse" and "Rates and estimates" apply, its crash classes, rule and retry rounds with them, each MTP arm tested against its own condition's baseline, with these changes. Thinking on at one in flight is estimated as thinking off is, and a prompt is left out of its comparisons if any counted request for it in one of that condition's arms fails Phase A's 32-token or ending rule. With one request in flight each comparison needs, for each prompt kept, 3 of the 4 sub-blocks in which every request it uses counted, and is not judged with more than 15 of the 100 prompts left out or short; in flight it needs 4 of the 8 sub-blocks counted for both arms. Phase R's guard that no thinking-on arm runs at one request in flight does not apply to this phase's four arms that do. L and U compare two MTP arms directly, never through the baseline.

**Known negative.** Over the eight arms with one request in flight: a pair of arm and prompt is judged with at least 3 of 4 sub-blocks in which its request counted, and differs when its texts are not all the same. An arm with more than 10 prompts not judged is left out of it, and it and the comparisons that use it are not judged. It holds when at most 1 % of the judged pairs differ; a failure, or no arm that can be judged, withholds every verdict. In flight the text need not repeat, and the share of prompts whose text is the same in every block is described.

**Families.** Bonferroni within each, none across them. E: each of the twelve MTP arms against its condition's baseline at 99.58 % two-sided; faster when the interval lies above 1, eligible when its lower end is above 1.01. L, depth 1 over depth 2, and U, depth 2 over depth 3, four comparisons each, one a condition, with m = 4 fixed: each at 98.75 % one-sided (the ends of the two-sided 97.50 % interval). Shown more than 2 % slower when the upper end lies below 0.98. Where the lower end lies above 0.98, the report says the first of the two is shown not more than 2 % slower than the second (described, not judged).

**Decision.** At each condition, Phase A's preference for the smaller depth is applied to the three depths on these prompts, each compared with the next one only: the smallest eligible depth that is not shown more than 2 % slower than an eligible next one; no speculation if no depth is eligible. Depth 1 is not judged against depth 3. An arm that fails the crash rule is not eligible, and a comparison with it reads as not shown. There is no decision at a condition where a depth that does not fail the crash rule is not judged against no speculation, or where L or U between two arms that do not fail it is not judged, whether for want of prompts or sub-blocks or through the known negative. There is none at any condition when no verdicts are computed or the known negative fails or is not judged.

The README's depth 2 is **borne out** at a condition when the rule gives depth 2 there, neither depth 1 nor depth 3 fails the crash rule, L was judged, and U was judged and does not show depth 2 more than 2 % slower than depth 3. The README then says so, and whether depth 2 was shown not more than 2 % slower than depth 3. Where there is a decision and it does not bear depth 2 out, the README keeps its setting, says beside it that prompts not used to choose it did not bear it out, and gives what they showed, naming any depth that failed the crash rule. Where there is no decision, it keeps its setting and says the new prompts did not decide it there. This phase changes no setting by itself: a setting chosen from these prompts would again be chosen on the prompts that judge it.

**No verdicts, stopped runs, reruns and activity.** Phase R's paragraphs of those names apply, with `analysis/s_report.py`, this phase's arms, files and load pilot, and `ACTIVITY.txt` written before the report first prints a run's report.

**Scoring.** Each range and direction in the numbered list, and a prediction that depth 2 is borne out if there is one, is scored on its own. A range holds when the comparison's estimate, rounded half up to two decimals, lies within it, ends included; a direction holds when the verdict is it; a prediction that depth 2 is borne out holds when the condition's decision bears it out. The first prediction holds or fails as the known negative does, and is not scored when it is not judged or the run's build, file, prompts, design or manifest settings are not the registered ones. No other is scored when no verdicts are computed or the known negative fails or is not judged; nor a range or direction when its comparison is not judged or uses an arm that fails the crash rule; nor a prediction that depth 2 is borne out where there is no decision at its condition.

**Load pilot.** Before the run, `D_PILOT=load-s1`, with the offsets at 0, starts each of the sixteen arms once with the run's argv and request bodies, warms it up and sends the first two prompts of Phase H's file, and each MTP arm at two and four in flight 20 further prompts of that file, those Phase P's pilot sent. No prompt of Phase S's file reaches a server before the run. A check confirms Phase R's load-pilot checks for every arm, with these changes: each depth-n arm's logged `n_max` is n, and over its first two prompts each MTP arm accepts at least its floor, 0.341 at depth 1, 0.256 at depth 2 and 0.191 at depth 3 (half of the same depth's acceptance over those prompts in earlier runs with thinking on). Phase R's rules on repeating a failed pilot, and on a crash or a hang, apply.

**Error rates.** At a condition L and U can each err in the direction tested, and E over its three arms in the direction of a gain: at the nominal levels at most 3.125 % a condition and 12.5 % over the four, by the union bound. Bearing depth 2 out is not finding it the best of the three: it says depth 1 was shown more than 2 % slower, or is not eligible, and depth 2 was not shown more than 2 % slower than depth 3.

**Predictions.** From `analysis/s_predictions.py`, a derivation and not evidence; the numbered list below is printed there word for word. Each range is exp(ln g +- (1.96 sd + s)) spanning every stand-in the output lists, each of which ran at temperature 0. Here sd holds the spread of another 100 prompts of the same kinds (in flight, from each request's own decode rate) and each run's block term. s is 0.0044 for another session on this build (Phase N against Phase P), plus ln 1.01665 = 0.0165 for a stand-in from the #33778 build. A direction, or that depth 2 is borne out, is predicted only where that outcome has probability at least 0.8 for every stand-in and both signs of s. The new prompts may differ from Phase H's in ways this derivation does not hold: that is what the phase tests. The stand-ins from Phase R count every sub-block, those its collapse rule removed included, so some of them at two and four in flight differ from its report in the third or fourth decimal.

1. The known negative holds over the arms with one request in flight that it can judge.
2. Family E: depths 1 and 2 are faster than no speculation at all four conditions, and depth 3 with thinking on at one request in flight. Depth 3 at the other three conditions is not predicted: no run has measured it there.
3. Depth 2 over no speculation rounds to 1.38 to 1.49 thinking on, one request at a time; 1.47 to 1.54 thinking off, one request at a time; 1.20 to 1.25 thinking on, two requests in flight; 1.16 to 1.22 thinking on, four requests in flight.
4. Family L, depth 1 against depth 2: shown more than 2 % slower at all four conditions, its estimate rounding within 0.87 to 0.93 thinking on, one request at a time; 0.88 to 0.91 thinking off, one request at a time; 0.94 to 0.96 thinking on, two requests in flight; 0.91 to 0.95 thinking on, four requests in flight.
5. Family U, depth 2 against depth 3: no verdict is predicted at any condition. With thinking on at one request in flight the estimate is predicted to round within 0.95 to 1.02.
6. For no condition is it predicted that depth 2 is borne out: each turns on depth 3, which no run has measured with thinking off or in flight, and with thinking on the stand-ins do not all put the probability that depth 2 is not shown more than 2 % slower than depth 3 at 0.8 or more.

**Size and precision.** With one request in flight and thinking on, the upper end of U's interval lies about 1.5 % above its estimate. From Phase N's spread the probability of "shown" is 0.24 where depth 2 truly runs at 0.97 of depth 3's rate and 0.81 at 0.96; the output lists it over more true ratios. So where depth 2 is borne out at that condition, a loss of 4 % or more against depth 3 would probably have been shown, and a smaller one need not have been. No run has measured depth 3 at the other three conditions, so their power is not computed. The in-flight estimator (Phase P's family F) has no term for the choice of prompts: its verdicts at two and four in flight are about these 100 prompts, and only the ranges above allow for another 100.

**Cost.** The arm-runs take about 8.3 h, from Phase N's and Phase R's arm-run times, depth 1 with thinking on timed by Phase I's ratio and depth 3 elsewhere as depth 2. Phase R's two preflights took 126 and 126 min. An overrun runs to completion.

**Described, not judged.** Every ratio beside the same ratio on Phase H's prompts from Phases M, I, N and R, at two and four in flight with and without the sub-blocks the collapse rule removes; each ratio by kind; acceptance by draft position; tokens a step and step cost at one in flight; the share of prompts on which each depth was fastest; peak memory; clocks and power in decode windows; crashes by arm, class and server instance; every Xid line; and Phase N's grading of GSM8K and HumanEval for all sixteen arms.

**What the harness must do.** Beyond what Phase R's does:

- `D_RUN=s1` and `D_PILOT=load-s1` in `bench/run_d.sh`; the sixteen arms; the schedule, checked against `analysis/s_predictions_output.md`, each record's block index its sub-block.
- The run reads `bench/prompts/s_prompts.jsonl` and refuses any other sha256; the load pilot reads Phase H's file and refuses this phase's; each with a mutation.
- The new file as the only model; each depth's argv as above; a refusal of any arm not in the list.
- `bench/s_prompts.py check` before the run, and a grader for this phase's GSM8K and HumanEval prompts, their answers committed from the pinned sources and checked as Phase N's grader checks its own: `analysis/n_grade.py` reads Phase H's prompts and would grade nothing here.
- The families, the rule and the decision as functions in `analysis/s_predictions.py` (`family_e`, `family_n`, `chosen`, `decision`), imported by `analysis/s_report.py`, whose committed report is byte for byte its output from the run's directory.
- Tests over all sixteen arms, and each new guard with a mutation in `tests/mutate.py` that the suite kills.

**Not in this phase.** Depths above 3; the earlier file; long prompts, whose depth was chosen on Phase G's and J's documents, which this phase does not replace; prompts from other sources or in other languages; sampling other than temperature 0; numbers in flight other than one, two and four; thinking off above one request in flight; the power limit; the clock offsets; the quality of the text beyond the described grading.

### Phase S's first run, and why it is run again, 2026-12-29

The first run, `results/s1_20261228_122242`, completed. Its measured window ran from 14:48:30 on 2026-12-28, by
`env.txt`, to 00:49:44 on 2026-12-29, by `RUN_COMPLETE`. At 21:56:06, inside that window, the session that had
started the run read the output file of its own background task, which held the path of the chain's log, and a
second later it read that log. The output file is not the chain's log, so the first of the two calls breaks
"Activity during the run". The run's `ACTIVITY.txt` and `STOPPED.txt` say so, and it gets no verdicts. Neither
call read a file of the run's directory, so by "Stopped runs and reruns" it is run once more, from the start and
with the same seed. When this was written, none of the run's result files had been opened and no report of it had
been printed.

### Phase S results, 2026-12-29

Run `results/s1_20261229_032951`, on `a3c7ddc`, after the load pilot
`results/pilot/sload_20261228_093137` on `7215a7b`, an ancestor of it, which
the driver's control accepted (`s_control_check.txt`). The registration merged
on GitHub at 06:23:06 on 2026-12-28; this run's driver started at 03:29:51 on
2026-12-29, wrote env.txt at 05:55:23 after its preflight, and `RUN_COMPLETE`
at 15:52:01 (+08:00). Report: `analysis/s_report_s1_20261229_032951.md`
(`analysis/s_report.py`), as first printed. The host's name is replaced by
`<host>` in four record files (`HOSTNAME.txt`), and the runner's one file of
all the records, over GitHub's limit for a file, is left out
(`ALL_RESULTS.txt`).

**The first run**, `results/s1_20261228_122242`, on `7215a7b`, ran from
12:22:42 on 2026-12-28 to `RUN_COMPLETE` at 00:49:44 on 2026-12-29. At
21:56:06, inside its measured window, the session that had started it read the
output file of its own background task (`ACTIVITY.txt`), so it gets no
verdicts (`STOPPED.txt`) and none of its rates is scored. The run above is the
phase's one rerun.

**Requests and crashes.** 9,600 of 9,600 requests counted, no arm-run was run
again, no server crashed and the kernel log holds no Xid line; the first run
had no crash either. The known negative held: 0 of 800 judged pairs of arm and
prompt differ between sub-blocks with one request in flight. With thinking on,
729 of the 8,000 requests ran to the 2,048-token cap while still reasoning and
returned no answer: 152 of 1,600 at one request in flight, 287 of 3,200 at two
and 290 of 3,200 at four.

**Verdicts.** With one request in flight, thinking on and off, the rule gives
depth 2, and the README's depth 2 is borne out: with thinking on, depth 2 was
shown not more than 2 % slower than depth 3; with thinking off it was not.
With two and four requests in flight there is no decision, since at each a
comparison the rule needs kept fewer than 4 of its 8 sub-blocks. All 17
predictions that could be scored were correct; 6 could not be, their
comparisons not judged.

| comparison | thinking on, one at a time | thinking off, one at a time | two in flight | four in flight |
|---|---|---|---|---|
| depth 1 over no speculation | 1.3324 (1.3107 to 1.3544) | 1.3563 (1.3319 to 1.3812) | 1.1585 (1.1543 to 1.1627) | 1.0996 (1.0965 to 1.1027) |
| depth 2 over no speculation | 1.4690 (1.4209 to 1.5188) | 1.5136 (1.4594 to 1.5698) | not judged | 1.1795 (1.1600 to 1.1993) |
| depth 3 over no speculation | 1.4583 (1.3891 to 1.5308) | 1.5403 (1.4617 to 1.6232) | not judged | 1.1736 (1.1603 to 1.1870) |
| depth 1 over depth 2 | 0.9070 (0.8938 to 0.9203) | 0.8961 (0.8817 to 0.9107) | not judged | not judged |
| depth 2 over depth 3 | 1.0074 (0.9915 to 1.0235) | 0.9826 (0.9655 to 1.0001) | not judged | not judged |

Family E's intervals are two-sided 99.58 %; L's and U's two-sided 97.50 %,
whose ends are the one-sided 98.75 % bounds. With one request in flight they
are over 99 prompts with thinking on and 95 with it off, 1 and 5 left out.
Each comparison judged in flight used 4 of its 8 sub-blocks, the fewest the
rule allows. In flight, 32 counted collapses, on 5 prompts, removed
sub-blocks, and the arm without speculation collapsed on 3 of those prompts
too (8 collapses, listed). With the removed sub-blocks kept in (described, not
judged), depth 1 over depth 2 is 0.9536 and 0.9336, and depth 2 over depth 3
1.0479 and 1.0044, at two and four in flight. Numbers in flight other than
one, two and four, and thinking off with more than one request in flight, were
not measured. No setting changes.

**Activity.** `ACTIVITY.txt` records no tool call in the run's measured
window, no subagent, and 2 SSH logins of the operator's account, at 08:52 and
15:07. It found no breach of the activity rule.

## Phase T: Phase S's single-request conditions on a second host

Registered before any Phase T load pilot or run. On the second host, before this was committed, llama.cpp had been built, `llama-server --list-devices` had run, the model file had been copied there and checked against its sha256, and the driver had been rehearsed with Phase H's prompts, one server killed on purpose; no prompt of Phase S's file had been sent to a server there, and no rate measured there had been read. `python3 analysis/t_predictions.py --section` prints this section whole. Any later revision is listed at the end of this section with what had run by then.

**Why.** Every run of this study ran on one host, a KVM guest. Phase S, on 100 prompts no earlier run had used, gave depth 2 with thinking on and depth 2 with thinking off, one request at a time, and bore it out at both. Whether the same rule on the same prompts gives the same decision on another machine has not been tested.

**The second host.** Bare metal, with no hypervisor: an Intel i9-13900K (8 P-cores of two threads each and 16 E-cores), 31 GiB of memory, Ubuntu 24.04.5, kernel 7.0.0-44-generic, NVIDIA driver 580.196.07, and one RTX 3090 with 24,115 MiB of CUDA memory whose default and maximum power limit are 350 W. Its boot service sets the 350 W limit and locks the memory clock at 9,751 MHz and the graphics clock at 2,100 MHz. Its clock offsets are 0. Other people use it, and it has a desktop session that held 234 MiB of the card's memory when idle.

**Questions.** With thinking on and with thinking off, one request at a time, at temperature 0, on Phase S's prompts: Phase S's E (is each of depths 1, 2 and 3 faster than no speculation, and by more than 1 %), L (is depth 1 more than 2 % slower than depth 2) and U (is depth 2 more than 2 % slower than depth 3).

**Phase S's, unchanged.** The prompts (`bench/prompts/s_prompts.jsonl`, sha256 `125460a68d13d3c0b14e7e8dce790e525ed0406f81bae3996e8632cfd9b6b4b0`), the model file and its two splits, llama.cpp's commit and each server's flags, the requests, the eight arms of the single-request conditions, the known negative, the collapse rule, rates and estimates, the families at the interval levels Phase S set (computed for four conditions and not recomputed for two), the decision rule and what bears the README's depth out, the crash rule and the retry rounds, and the error rates at a condition.

**Arms.** Eight, in one invocation of the driver:

1. `baseline-u4897f07-mtp1207`
2. `spec-mtpe-n1-u4897f07-mtp1207`
3. `spec-mtpe-n2-u4897f07-mtp1207`
4. `spec-mtpe-n3-u4897f07-mtp1207`
5. `baseline-u4897f07-mtp1207-think0`
6. `spec-mtpe-n1-u4897f07-mtp1207-think0`
7. `spec-mtpe-n2-u4897f07-mtp1207-think0`
8. `spec-mtpe-n3-u4897f07-mtp1207-think0`

**Schedule.** Phase S's, with the sub-blocks of two and of four requests in flight left out and the others in Phase S's order: eight super-blocks of one sub-block each, thinking on in the even ones and thinking off in the odd. Each condition keeps its 4 x 4 Williams square.

**The build.** llama.cpp at Phase N's commit, built on the second host with gcc 13.3.0 (this study's host used 14.2.0) and CUDA 13.3.1's nvcc 13.3.73, cudart 13.3.29 and cuBLAS 13.6.0.2, configured as Phase N's build was with `-DGGML_CCACHE=OFF` and `-DCUDAToolkit_ROOT` added, and without TLS, the OpenSSL headers not being installed there. Its record is `docs/builds/4897f0762-second-host.PROVENANCE.txt` (sha256 `06edc672ed97963d136408179d5bfabb097a04e2d8a08be042c9e296d4d821a0`). The cuBLAS, cuBLASLt and cudart files a server there maps are byte for byte those of Phase S's servers, and each of the 7,091 GPU kernels in its libggml-cuda has the same instructions as in Phase N's build; their symbol names differ in hashes of source paths. The web UI built into llama-server differs, and every server runs with `--no-webui`.

**What differs from Phase S.**

| | Phase S | Phase T |
|---|---|---|
| NVIDIA driver | 610.43.02 | 580.196.07 |
| power limit | 420 W | 350 W, the card's maximum |
| clock offsets | set to 0 for the run and restored | 0 as booted, never set, read at the start and end |
| clock locks | none | the boot service's two locks removed before the run and restored after it; under load the memory clock is 9,501 MHz, which this study's host held at stock clocks in Phase K |
| CPUs | server 0-7, client 8-10, samplers 11 | server 0, 2, 4, 6, 8, 10, 12, 14 (one thread of each P-core), client 16-18, sampler 19 |
| memory | not capped | the run capped at 26 GiB, with no swap |
| privilege | the driver used sudo | the driver uses none |
| kernel log | `sudo journalctl -k` | `journalctl -k`, its NVRM lines alone |
| VRAM temperature | tried through sudo, none read | not tried, which needs root |
| a stopped server's memory | back within 128 MiB of its start | within 512 MiB, the card also driving a desktop |
| unit tests | run on the host before the run | run on this study's host at the run's commit, their output committed with the run; the second host runs the host's checks |
| records | as the driver writes them | no hostname, account name or other user's process; the card's UUID replaced before the commit |

**Interference.** Each second the card's state, its compute processes, each process's use of the card, the run's swap and the processors' busy time are sampled, and every 30 s the boot service's start and `dpkg.log` are read. The driver stops the run at the first sample that shows any of these, and the report computes no verdict and scores no prediction from a run whose records show one:

- a compute process on the card that is not one of the run's;
- more than 5 samples in any 60 s in which a server of the run and a process not of the run, a desktop program among them, each used 10 % or more of the card's shader, encoder or decoder time, by NVML's per-process reading;
- more than 1,024 MiB of the card's memory held by none of the run's servers, the driver's own reservation (461 MiB there) not counted, or a server's share of it unreadable;
- processor time outside the run's processes, averaged over any 60 s, more than 0.5 core above the load pilot's median over such windows;
- a process of the run with memory in swap;
- a memory clock other than 9,501 MHz in more than 1 % of the samples with utilisation of 50 % or more and a server of the run on the card, counted over the whole run (the driver stops sooner when more than 50 % of 300 or more such samples are);
- a power limit other than 350 W;
- the card's sampler silent for more than 30 s, or the boot service or `dpkg.log` unreadable;
- the boot service started again, an NVIDIA or CUDA package installed, upgraded or removed, or a reboot;
- a file at `/var/tmp/qwen4t-stop`, which anyone on the host may make to ask the run to stop.

The rule on others' use asks for both at once because a server reading its model in barely uses the card: in rehearsals of this harness, NVML's reading then gave another process, the desktop's shell in a reproduction, up to 63 % of the card while the server showed less than 10 %.

**The operator.** From the driver's start to `RUN_COMPLETE`, or, for a run that ends without it, to the driver's exit, the operator's machine opens no SSH connection to the second host. Before the report first prints a run's report, the operator's session logs are read for this, and what they show is written to `ACTIVITY.txt` with one line `SSH connections to the second host from the driver's start to its end: N`; unless N is 0 it is a breach, written to `STOPPED.txt` too, and the report computes no verdict and scores no prediction.

**No verdicts, stopped runs and reruns.** Phase S's, with `analysis/t_report.py`, this phase's arms, files and load pilot, the interference rules above, and the operator rule above in place of the activity rule's tool calls on the host. The offsets are not zeroed for the run, and the report asks for them read as 0 at its start and end. A run stopped by an interference rule, the stop file among them, or by the unit's 10-hour cap is stopped by something other than the operator. There is one rerun in all, after a dated note. As there, a completed run whose known negative fails or cannot be judged is not run again unless the operator rule was broken or its build, files, prompts, design or manifest settings were not the registered ones; an interference the report finds in it does not change that. The report also asks the run's samples for one in which NVML's per-process reading gives a server of the run 50 % or more, so that the reading that watches others is known to work.

**The driver** runs under an ordinary account with `NoNewPrivileges`, so nothing it starts can gain privilege, inside a temporary systemd unit. The unit removes the clock locks and stops the daily package timers before the driver starts, and restores both after it stops. The driver refuses another kernel or NVIDIA driver than the ones above, and starts nothing while apt's daily services are running. As Phase S's, it writes a pilot's or a run's directory only once every check before the first server has passed; a refusal before that is neither, and the unit's log keeps it.

**Load pilot.** Before the run, `python3 bench/t_run.py --pilot` on the second host: each of the eight arms once with the run's argv and request bodies, warmed up and sent the first 2 prompts of Phase H's file. Its control is Phase S's for these arms with this card's memory total: each depth-n arm's logged `n_max` is n, and each MTP arm accepts at least its floor over those prompts, 0.341 at depth 1, 0.256 at depth 2 and 0.191 at depth 3. It also requires the card at offsets 0 and 350 W at its start and end, no interference, a sample in which NVML's per-process reading gives a server of the run 50 % or more, and 60 s windows from which the median of other processes' cores is taken, a median of at most 0.5 core. Phase S's rules on a failed pilot, a crash and a hang apply. The run starts only from a passing pilot at its commit, or at an ancestor of it that differs in this file alone.

**Predictions.** Guesses from Phase S's figures and the facts above; no verdict depends on them. The processor, the virtual machine, the driver, the kernel, the power limit and the card all differ at once, so no difference between the two hosts' figures will be put down to any one of them. In Phase K, at 420 W, the card drew 382.9 W in depth 3's decode windows and 369.4 W in depth 2's, and at a 350 W limit depth 3's rate was estimated 0.9 % lower and depth 2's 0.5 % lower, the second not told apart from no difference; with thinking off Phase S read depth 2 over depth 3 at 0.9826.

1. The known negative holds over the eight arms that it can judge.
2. The rule gives depth 2 and bears it out, thinking on and thinking off, and family L shows depth 1 more than 2 % slower than depth 2 at both.
3. Depths 1, 2 and 3 over no speculation round to within 1.27 to 1.40, 1.40 to 1.54 and 1.39 to 1.53 with thinking on, and 1.29 to 1.42, 1.44 to 1.59 and 1.46 to 1.62 with thinking off.
4. For each of the eight arms and each of the 100 prompts, the response's text is the one Phase S's judged run recorded for that arm and prompt, and its drafted and accepted counts are that run's.

**Scoring.** As Phase S's, each range and direction on its own, and no prediction is scored from a stopped run, or from one whose records show interference or a connection. The fourth holds only if all 800 arm-and-prompt pairs agree: it is wrong when any pair differs, and not scored when none differs but one lacks a counted response; the report gives how many differ.

**What the README says.** At each condition, one of these; the README's setting stays in every case, and the sentence speaks for these 100 prompts and this host alone.

| outcome | sentence |
|---|---|
| borne out, and depth 2 shown not more than 2 % slower than depth 3 | On a second host (bare metal, its RTX 3090 at 350 W), the same rule on the same prompts also gave depth 2 with thinking {on\|off}, and depth 2 was shown not more than 2 % slower than depth 3. |
| borne out, and that not shown | On a second host (bare metal, its RTX 3090 at 350 W), the same rule on the same prompts also gave depth 2 with thinking {on\|off}; whether depth 2 is within 2 % of depth 3 was not shown there. |
| depth 2, not borne out | On a second host (bare metal, its RTX 3090 at 350 W), the same rule on the same prompts gave depth 2 with thinking {on\|off} without bearing it out; the README's setting stays. |
| another depth, or no speculation | On a second host (bare metal, its RTX 3090 at 350 W), the same rule on the same prompts gave {depth N\|no speculation} with thinking {on\|off}; the README's setting stays. |
| no decision | A second host reached no decision with thinking {on\|off}. |
| no verdicts after the one rerun | A run on a second host gave no verdicts: {the reason}. |
| the phase never runs | Nothing; a dated note in this section says why. |

### Phase T results, 2027-01-01

Run `results/t1_20261231_141350`, on the second host, on `a5dd5fb`, after the
load pilot `results/pilot/tload_20261230_214912`, on the same commit, which
the driver's control accepted. The registration merged on GitHub at 08:37:18
on 2026-12-30; the driver started at 14:13:50 on 2026-12-31 and wrote
`RUN_COMPLETE` at 17:58:06 (+08:00). Report:
`analysis/t_report_t1_20261231_141350.md` (`analysis/t_report.py`), as first
printed. `analysis/t_results.py` prints this section.

**Before the run.** A first load pilot was refused at preflight, less than 24
GiB of memory being available, and wrote no directory; `unit.log` holds what
it read. The operator then closed 113 crash dialogs and deleted 93 crash
reports that a job of the operator's for another project had left on the host,
and the next pilot passed. A snap refresh that fell due during the run was
held for 11 hours, with root (`HOST_NOTES.txt` records both).

**Requests and crashes.** 3,200 of 3,200 requests counted, no arm-run was run
again, no server crashed and the kernel log holds no Xid line. The known
negative held: 0 of 800 judged pairs of arm and prompt differ between
sub-blocks.

**Verdicts.** Thinking on and off, the rule gives depth 2 and the README's
depth 2 is borne out: with thinking on, depth 2 was shown not more than 2 %
slower than depth 3; with thinking off it was not. All 12 predictions were
correct, among them that every response's text and draft counts would be those
of Phase S's judged run.

| comparison | thinking on | Phase S | thinking off | Phase S |
|---|---|---|---|---|
| depth 1 over no speculation | 1.3334 (1.3117 to 1.3555) | 1.3324 | 1.3574 (1.3329 to 1.3823) | 1.3563 |
| depth 2 over no speculation | 1.4598 (1.4115 to 1.5097) | 1.4690 | 1.5057 (1.4517 to 1.5617) | 1.5136 |
| depth 3 over no speculation | 1.4383 (1.3695 to 1.5106) | 1.4583 | 1.5208 (1.4423 to 1.6036) | 1.5403 |
| depth 1 over depth 2 | 0.9135 (0.9001 to 0.9270) | 0.9070 | 0.9015 (0.8870 to 0.9162) | 0.8961 |
| depth 2 over depth 3 | 1.0149 (0.9989 to 1.0312) | 1.0074 | 0.9901 (0.9731 to 1.0074) | 0.9826 |

Family E's intervals are two-sided 99.58 %; L's and U's two-sided 97.50 %,
whose ends are the one-sided 98.75 % bounds. They are over 99 prompts with
thinking on and 95 with it off. No setting changes.

**The host during the run.** `ACTIVITY.txt` records that the operator's
machine opened no SSH connection to it from the driver's start to its end; the
connection that started the driver, opened before it, stayed open for 45
seconds after the start. No compute process but the run's was on the card.
NVML's per-process reading gave a process not of the run 10 % or more of the
card in 233 of 13,415 samples, at most 84 %, 38 of them while a server of the
run had 10 % or more too, within the interference rules.

**Records.** Before the commit, `bench/t_scrub.py` replaced the card's UUID in
the run's and the load pilot's records, and the path of the home directory on
the first host in `preflight_tests.txt`, the output of the unit tests run
there (`SCRUB.txt` in each).

## Phase V: draft depth with two and four requests in flight, thinking on and off, on prompts no run has used

Registered before any Phase V load pilot or run: none had taken place when this was first committed, and no prompt of its file had been sent to a server. Every planning figure below is printed by `analysis/v_predictions.py` from committed records, its output is `analysis/v_predictions_output.md`, and `python3 analysis/v_predictions.py --section` prints this section whole. The harness is written after this text; what it must do is listed under "What the harness must do". Any later revision is listed at the end of this section with what had run by then.

**Why.** With two and four requests in flight Phase S made no decision: an MTP arm repeated a response in some sub-blocks, Phase S's rule removed those sub-blocks from the arm's comparisons, and at neither number did a comparison between two depths keep the four sub-blocks it needs. With thinking off, no run of this study has put more than one request in flight.

**Questions.** At each of four conditions (thinking on and thinking off, each with two and with four requests in flight), on Phase N's build and argv at stock clocks and 420 W, at temperature 0, with the new file and responses of up to 2,048 tokens, on the prompts below:

- E: is each of depths 1, 2 and 3 faster than no speculation, and by more than 1 %?
- L: is depth 1 more than 2 % slower than depth 2?
- U: is depth 2 more than 2 % slower than depth 3?

**A rule changed after Phase S's data.** Phase V keeps every sub-block, one with a repeated response (Phase R's "Collapse") included. This was decided after reading Phase S's data, and it is applied to prompts no run has used. In the MTP arms of Phases S, R and P in flight, a repeated request decodes 7.4 % faster than the same prompt's other requests of the same run and arm and holds 2.4 % of its arm-run's tokens; an arm-run with one differs from the same arm's arm-runs without one by +0.07 % (37 arm-runs); and over Phase S's 9 comparisons in flight that can be computed both ways, every sub-block against the sub-blocks without a repeat differs by +0.01 % on average and 0.21 % at most, against the 2 % margin of L and U. Under this rule Phase S's judged run would give depth 2 at two and depth 2 at four requests in flight; Phase S's conclusions stand. Repeated responses are counted and listed as before, and each comparison is also given without the sub-blocks in which one of its MTP arms holds one, as Phase S removed them, with no verdict.

**The prompts.** `bench/prompts/v_prompts.jsonl` (sha256 `8cc9e3bde2157077dc8b1700417444ed5de33dfe9c41716914471e36307c7948`), which `bench/v_prompts.py` chooses by Phase H's rule from Phase H's three pinned sources, as Phase S did: where Phase H took the ten eligible items of each of its ten kinds with the lowest keys and Phase S the next ten, Phase V takes the ten after those. An item whose text is one of Phase H's or Phase S's, or one already taken, is passed over. The 100 prompts share no tag and no text with theirs, and are sent in key order.

**The build, the file and the server.** As Phase S's for requests in flight: upstream llama.cpp at 4897f076248f6198d9d1f0679f5c2219156f9aa8 with its build record and checks, and Phase N's argv for its Qwen4 arm with `--parallel N -cb` and `-c` at N times 16384 at N in flight. The model is the new file of `unsloth/Qwen4-35B-A3B-GGUF` (`models/UD-IQ4_XS-mtp1207/`, revision 9bf175881f7277a5721b020e78d42b0983b07cb1) alone, its splits checked against the sha256 and sizes Phase R registered. A depth-n arm is Phase N's argv with `--spec-draft-n-max n --spec-draft-n-min 1`, greedy drafts, `--spec-draft-p-min 0`.

**Arms.** 20, in one invocation of the driver: four for each condition and the control's four names.

1. `baseline-u4897f07-mtp1207-c2`: no speculation, thinking on, two requests in flight
2. `spec-mtpe-n1-u4897f07-mtp1207-c2`: depth 1, thinking on, two requests in flight
3. `spec-mtpe-n2-u4897f07-mtp1207-c2`: depth 2, thinking on, two requests in flight
4. `spec-mtpe-n3-u4897f07-mtp1207-c2`: depth 3, thinking on, two requests in flight
5. `baseline-u4897f07-mtp1207-c4`: no speculation, thinking on, four requests in flight
6. `spec-mtpe-n1-u4897f07-mtp1207-c4`: depth 1, thinking on, four requests in flight
7. `spec-mtpe-n2-u4897f07-mtp1207-c4`: depth 2, thinking on, four requests in flight
8. `spec-mtpe-n3-u4897f07-mtp1207-c4`: depth 3, thinking on, four requests in flight
9. `baseline-u4897f07-mtp1207-think0-c2`: no speculation, thinking off, two requests in flight
10. `spec-mtpe-n1-u4897f07-mtp1207-think0-c2`: depth 1, thinking off, two requests in flight
11. `spec-mtpe-n2-u4897f07-mtp1207-think0-c2`: depth 2, thinking off, two requests in flight
12. `spec-mtpe-n3-u4897f07-mtp1207-think0-c2`: depth 3, thinking off, two requests in flight
13. `baseline-u4897f07-mtp1207-think0-c4`: no speculation, thinking off, four requests in flight
14. `spec-mtpe-n1-u4897f07-mtp1207-think0-c4`: depth 1, thinking off, four requests in flight
15. `spec-mtpe-n2-u4897f07-mtp1207-think0-c4`: depth 2, thinking off, four requests in flight
16. `spec-mtpe-n3-u4897f07-mtp1207-think0-c4`: depth 3, thinking off, four requests in flight
17. `baseline-u4897f07-mtp1207-aa1-c4`: the control, name 1, thinking on, no speculation at four requests in flight
18. `baseline-u4897f07-mtp1207-aa2-c4`: the control, name 2, thinking on, no speculation at four requests in flight
19. `baseline-u4897f07-mtp1207-aa1-think0-c4`: the control, name 1, thinking off, no speculation at four requests in flight
20. `baseline-u4897f07-mtp1207-aa2-think0-c4`: the control, name 2, thinking off, no speculation at four requests in flight

**The control.** No speculation against itself at four requests in flight, under two names of its own with the argv and request bodies of that condition's arm. With thinking on and with thinking off, 4 sub-blocks each, each name first in two. The estimate is the mean over the sub-blocks of the log ratio of name 2's rate to name 1's, and the control holds when it lies within 0.99 to 1.01, ends included. A control that fails or cannot be estimated withholds every verdict of its thinking mode's two conditions. It cannot be estimated unless all 4 of its sub-blocks are counted for both names.

**Schedule.** Every condition's arms run in two 4 x 4 Williams squares (8 sub-blocks), so within a condition each arm takes each position and follows each other arm equally often. The rows are the runner's `williams_square` over each condition's arms in the order listed above, shuffled with one `random.Random(20270103)`, drawn for c2, c4, c2-off, c4-off, then each again. The 40 sub-blocks run in 8 super-blocks of five: a control sub-block (thinking on where the super-block's number s, counted from 0, is even, off where it is odd, its sub-block s // 2), then sub-block s of the four conditions rotated left by s mod 4. `analysis/v_predictions_output.md` lists them. A comparison's block is the sub-block, and every comparison is within one condition.

**Requests.** Phase S's for requests in flight, on the prompts above: each prompt once an arm-run, in the file's order, temperature 0, `cache_prompt` false, streamed; thinking off by `chat_template_kwargs {"enable_thinking": false}` in a `-think0` arm; N client workers draw from one queue, worker w naming slot w, and the warm-up is N requests at once.

**Rules.** Phase S's for requests in flight apply (Phase R's "Rules" and "Rates and estimates", its crash classes and retry rounds, each MTP arm tested against its condition's baseline), with these changes. An arm-run's rate is its rate while the server is full, over every request. A repeated response is counted and listed, and removes nothing. With thinking off, a response holding reasoning text, of a counted arm-run or not, leaves the two thinking-off conditions without verdicts. A response under 32 tokens is counted and listed; the 32-token rule of one request in flight does not apply, since here the unit is the arm-run. A comparison needs 4 of its 8 sub-blocks counted for both arms.

**Families.** Bonferroni within each, none across them. E: each of the twelve MTP arms against its condition's baseline at 99.58 % two-sided; faster when the interval lies above 1, eligible when its lower end is above 1.01. L, depth 1 over depth 2, and U, depth 2 over depth 3, four comparisons each, one a condition, each at 98.75 % one-sided (the ends of the two-sided 97.50 % interval): shown more than 2 % slower when the upper end lies below 0.98. Each estimate is the mean over sub-blocks of the log ratio of the two arm-runs' rates, with a t interval on one fewer degrees of freedom than sub-blocks. Where the lower end of L's or U's lies above 0.98, the report says the first of the two is shown not more than 2 % slower than the second (described, not judged).

**Decision.** Phase S's rule at each condition: the smallest eligible depth that is not shown more than 2 % slower than an eligible next one; no speculation if no depth is eligible; depth 1 is not judged against depth 3. An arm that fails the crash rule is not eligible, and a comparison with it reads as not shown. There is no decision at a condition where a depth that does not fail the crash rule is not judged against no speculation, or where L or U between two arms that do not fail it is not judged; none at any condition when no verdicts are computed; and none in a thinking mode whose control fails or cannot be estimated. Depth 2 is **borne out** with thinking on at a condition when the rule gives depth 2 there, neither depth 1 nor depth 3 fails the crash rule, L was judged, and U was judged and does not show depth 2 more than 2 % slower than depth 3.

**What the README says.** With thinking on, at two and at four requests in flight, its setting of depth 2 is said to be borne out on these prompts, or not, with what they showed and any depth that failed the crash rule; where there is no decision, that the new prompts did not decide it. With thinking off, where the rule gives a depth, that these prompts chose it for that number in flight, and that the choice has not been tested on others; where there is no decision, that the phase did not decide it. This phase changes no setting by itself.

**No verdicts, stopped runs, reruns and activity.** Phase R's paragraphs of those names apply, with `analysis/v_report.py`, this phase's arms, files and load pilot, and `ACTIVITY.txt` written before the report first prints a run's report. Where Phase R's name the known negative, this phase reads the two controls: a completed run with no breach of the activity rule, in which either control fails or cannot be estimated, is not run again under this text unless its build, files, prompts, design or manifest settings were not the registered ones.

**Scoring.** Each range and direction in the numbered list, and the prediction that depth 2 is borne out, is scored on its own. A range holds when the comparison's estimate, rounded half up to two decimals, lies within it, ends included; a direction holds when the verdict is it; the last holds at a condition when its decision bears depth 2 out. The first holds or fails as the controls do, and is not scored when one cannot be estimated or the run's build, file, prompts, design or manifest settings are not the registered ones. No other is scored when no verdicts are computed; nor one for a thinking mode whose control fails; nor a range or direction when its comparison is not judged or uses an arm that fails the crash rule; nor the last at a condition without a decision.

**Load pilot.** Before the run, `D_PILOT=load-v1`, with the offsets at 0, starts each of the 20 arms once with the run's argv and request bodies, warms it up and sends the first two prompts of Phase H's file, and each MTP arm 20 further prompts of that file, those Phase P's pilot sent. No prompt of Phase V's file reaches a server before the run. The pilot is checked for every arm as Phase S's was: each depth-n arm's logged `n_max` is n, over its first two prompts each MTP arm accepts at least its floor, 0.341 at depth 1, 0.256 at depth 2, 0.191 at depth 3, and no response of a `-think0` arm holds reasoning text. Phase S's rules on repeating a failed pilot, and on a crash or a hang, apply.

**Error rates.** At a condition L and U can each err in the direction tested, and E over its three arms in the direction of a gain: at the nominal levels at most 3.125 % a condition and 12.5 % over the four, by the union bound. Bearing depth 2 out is not finding it the best of the three.

**Predictions.** From `analysis/v_predictions.py`, a derivation and not evidence; the numbered list below is printed there word for word. Each range is exp(ln g +- (1.96 sd + s + a)) spanning every stand-in the output lists: sd combines the spread of another 100 prompts of the same kinds and each run's sub-blocks, s is the session allowance of 0.44 %, and a is an allowance for a stand-in that did not run its condition. With thinking on the stand-ins are Phase S's and Phase R's runs, so those predictions repeat what was seen on other prompts. With thinking off no run of this study has put requests in flight: each figure is Phase S's ratio at one request in flight times the change its thinking-on ratios made from one in flight to that number, with a allowing half that change. A direction is predicted only where that outcome has probability at least 0.8 for every stand-in and both signs of the allowances.

1. The control holds with thinking on and with thinking off.
2. Family E: depths 1, 2 and 3 are faster than no speculation with thinking on at two and four requests in flight and with thinking off at two requests in flight; depths 2 and 3 are faster than no speculation with thinking off at four requests in flight. Not predicted: depth 1 with thinking off at four requests in flight.
3. Depth 2 over no speculation rounds to 1.19 to 1.25 with thinking on at two requests in flight; 1.15 to 1.22 with thinking on at four requests in flight; 1.09 to 1.44 with thinking off at two requests in flight; 1.04 to 1.42 with thinking off at four requests in flight.
4. Family L, depth 1 against depth 2: depth 1 shown more than 2 % slower with thinking on at two and four requests in flight and with thinking off at four requests in flight, its estimate rounding within 0.94 to 0.97 with thinking on at two requests in flight; 0.91 to 0.95 with thinking on at four requests in flight; 0.88 to 0.96 with thinking off at four requests in flight. Not predicted: with thinking off at two requests in flight.
5. Family U, depth 2 against depth 3: depth 2 not shown more than 2 % slower with thinking on at two and four requests in flight and with thinking off at two requests in flight, its estimate rounding within 1.03 to 1.06 with thinking on at two requests in flight; 0.99 to 1.02 with thinking on at four requests in flight; 0.97 to 1.08 with thinking off at two requests in flight. Not predicted: with thinking off at four requests in flight.
6. Depth 2 is borne out with thinking on at two and four requests in flight. Which depth the rule gives with thinking off is not predicted.

**Size and precision.** At the widest spread between sub-blocks Phase S showed in flight (0.78 %), the end of L's or U's interval lies about 0.79 % from its estimate, and one whose true ratio is 0.97 is shown more than 2 % slower with probability 0.80. The estimator has no term for the choice of prompts: the verdicts are about these 100 prompts, and only the ranges above allow for another 100.

**Cost.** The arm-runs and the gaps between them take about 9.4 h, from Phase S's arm-run times, a thinking-off arm in flight taken as its thinking-on time at the same number in flight, times its depth's ratio of thinking-off to thinking-on time at one in flight. Preflight and load pilot are extra. An overrun runs to completion.

**Described, not judged.** Every ratio beside the same ratio from Phases S and R, with and without the sub-blocks in which one of the comparison's MTP arms holds a repeated response; each ratio by kind; acceptance by draft position; the responses under 32 tokens; peak memory; clocks and power in decode windows; crashes by arm, class and server instance; and every Xid line.

**What the harness must do.** Beyond what Phase S's does:

- `D_RUN=v1` and `D_PILOT=load-v1` in `bench/run_d.sh`; the 20 arms, a `-think0` arm with requests in flight and the control's `-aa` names among them; the schedule, checked against `analysis/v_predictions_output.md`, each record's block index its sub-block.
- The run reads `bench/prompts/v_prompts.jsonl` and refuses any other sha256; the load pilot reads Phase H's file and refuses this phase's.
- `analysis/v_report.py`, whose committed report is byte for byte its output from the run's directory, with the families, the control and the decision as above.
- Tests over all the arms, and each new guard with a mutation in `tests/mutate.py` that the suite kills.

**Not in this phase.** Depths above 3; the earlier file; long prompts; numbers in flight other than two and four; one request in flight; sampling other than temperature 0; the power limit; the clock offsets; the quality of the responses, which is not graded.

### Phase V results, 2027-01-01

Run `results/v1_20270101_123000`, on `00f04a1`, after the load pilot
`results/pilot/vload_20270101_094856` on `954f69c`, an ancestor of it, which
the driver's control accepted (`v_control_check.txt`). The registration merged
on GitHub at 12:29:06 on 2027-01-01; the driver started at 12:30:00, wrote
env.txt at 14:42:48 after its preflight, and `RUN_COMPLETE` at 22:54:11
(+08:00). Report: `analysis/v_report_v1_20270101_123000.md`
(`analysis/v_report.py`), as first printed. The host's name is replaced by
`<host>` in the record files (`HOSTNAME.txt`), and the runner's one file of
all the records, over GitHub's limit for a file, is left out
(`ALL_RESULTS.txt`). `analysis/v_results.py` prints this section.

**Before the run.** The power limit was set from 450 to 420 W before the load
pilot and back to 450 W after the run (`HOST_CHANGES.log`). The host had
rebooted into kernel 6.12.122 on 2026-12-29; Phase S ran on 6.12.111, with the
same driver, 610.43.02. The load pilot's kernel.log holds three NVRM
NV_ERR_NO_MEMORY lines at 12:02:13, as Phase N's first load pilot's did. The
pilot passed its checks, and the run's kernel log holds no NVRM line.

**Requests and crashes.** 14,400 of 14,400 requests counted, no arm-run was
run again, no server crashed and the kernel log holds no Xid line. Both
controls held, thinking on at 1.0004 and thinking off at 0.9965. No response
with thinking off held reasoning text. With thinking on, 298 of the 7,200
requests ran to the 2,048-token cap while still reasoning and returned no
answer: 133 of 3,200 at two in flight and 165 of 4,000 at four.

**Verdicts.** The rule gives depth 2 at all four conditions. With thinking on
that is the README's depth, borne out at two and at four requests in flight:
depth 1 was shown more than 2 % slower than depth 2, and depth 2 was shown not
more than 2 % slower than depth 3; with thinking off these prompts chose depth
2 at both numbers in flight, and the choice has not been tested on others. At
four in flight with thinking off depth 3's estimate was higher, 1.2145 against
1.1865 times no speculation, and depth 2 was not shown to be within 2 % of it
(depth 2 over depth 3: 0.9770, 0.9640 to 0.9901). All 30 scored predictions
were correct.

| comparison | thinking on, two in flight | thinking on, four in flight | thinking off, two in flight | thinking off, four in flight |
|---|---|---|---|---|
| depth 1 over no speculation | 1.1617 (1.1561 to 1.1674) | 1.1019 (1.0944 to 1.1094) | 1.1689 (1.1638 to 1.1740) | 1.0981 (1.0836 to 1.1129) |
| depth 2 over no speculation | 1.2222 (1.2186 to 1.2258) | 1.1774 (1.1720 to 1.1829) | 1.2645 (1.2577 to 1.2713) | 1.1865 (1.1623 to 1.2112) |
| depth 3 over no speculation | 1.1658 (1.1614 to 1.1703) | 1.1764 (1.1676 to 1.1853) | 1.2305 (1.2179 to 1.2431) | 1.2145 (1.1872 to 1.2424) |
| depth 1 over depth 2 | 0.9505 (0.9474 to 0.9537) | 0.9358 (0.9306 to 0.9411) | 0.9244 (0.9218 to 0.9270) | 0.9255 (0.9123 to 0.9389) |
| depth 2 over depth 3 | 1.0483 (1.0454 to 1.0513) | 1.0009 (0.9957 to 1.0061) | 1.0277 (1.0196 to 1.0358) | 0.9770 (0.9640 to 0.9901) |

Family E's intervals are two-sided 99.58 %; L's and U's two-sided 97.50 %,
whose ends are the one-sided 98.75 % bounds. Every comparison used all 8
sub-blocks. As registered, a collapsed response removes nothing: 16 collapsed,
10 into repetition and 6 by the acceptance rule (from depth 2, at least 256
drafted tokens with 95 % or more accepted). Leaving out the sub-blocks of the
MTP arms that held one, as Phase S did, moves no estimate by more than 0.004
(described, not judged).

**The window.** `full_load_window`, the registered measure, ends the window at
the first completion after the last request is sent. In three MTP arm-runs
another worker finished 6.3 to 8.5 ms before that send, after the last prompt
had been taken from the queue, so the window ran 3.3 s longer with one worker
idle, and those arm-runs' rates are 0.15 to 0.28 % lower than they would be
with the window ended at that earlier completion. Ending it there instead
moves seven of the twenty ratios in the fourth decimal, by at most 0.0004, and
the ends of their intervals by at most 0.0012; it changes no verdict, decision
or prediction score.

**Activity.** `ACTIVITY.txt` records no tool call in the run's measured
window, no subagent and no SSH login. It found no breach of the activity rule.

## Phase W: draft depth across the card's clocks (registered before the run)

Registered before any Phase W load pilot or run. On the second host, before this was committed, llama.cpp had been built for this phase and the model file checked there against its sha256, and each of the four clock pairs below had been locked under a CUDA test load that is not llama.cpp, before and after the upgrade below; no Phase W arm had been started there. `python3 analysis/w_predictions.py --section` prints this section whole. Any later revision is listed at the end of this section with what had run by then.

**Why.** In Phase K, on the study host, a lower power limit lowered the card's SM clock by a different amount for each depth, and per unit of clock depth 3's rate moved least and no speculation's most (elasticities 0.525 and 0.614; depth 1's 0.578, depth 2's 0.564). A power limit moves the clock the card picks; Phase W locks the clocks instead and asks whether the depths' rates, against depth 2's, change with the core clock or with the memory clock.

**The second host.** Phase T's: its card, 350 W power limit, clock offsets of 0, a desktop session or the login screen, and other people who use it. Its NVIDIA driver and kernel are 580.196.11 and 7.0.0-56-generic, not Phase T's 580.196.07 and 7.0.0-44-generic: the host's own unattended upgrade installed them on 2027-01-01, after Phase T's run and after this phase's build, and the host was rebooted into both on 2027-01-02. Their packages are held with `apt-mark` until the phase ends, and neither the load pilot nor a block starts on any other. After that reboot, with nobody logged in, the login screen's shell took about 20 MiB of the card's memory a second once the screen had blanked, so the login screen does not blank during this phase.

**Clock pairs.** Core and memory clock both locked with `nvidia-smi -lgc` and `-lmc` before each block and unlocked after it:

| pair | core, MHz | memory, MHz | |
|---|---|---|---|
| g1695m9501 | 1695 | 9501 | the reference |
| g1200m9501 | 1200 | 9501 |  |
| g1695m5001 | 1695 | 5001 |  |
| g1200m5001 | 1200 | 5001 |  |

Under the test load, on that driver and kernel, each pair held in every sample, and the card drew 147 to 257 W, below the limit.

**Arms.** Seven, one request at a time, at temperature 0 and seed 42, at most 2,048 tokens: with thinking on no speculation and `draft-mtp` at depths 1, 2, 3 and 4, and with thinking off depths 2 and 3. The model file and its two splits, llama.cpp's commit and every other flag and request field are Phase S's for one request in flight.

1. `baseline-u4897f07-mtp1207`
2. `spec-mtpe-n1-u4897f07-mtp1207`
3. `spec-mtpe-n2-u4897f07-mtp1207`
4. `spec-mtpe-n3-u4897f07-mtp1207`
5. `spec-mtpe-n4-u4897f07-mtp1207`
6. `spec-mtpe-n2-u4897f07-mtp1207-think0`
7. `spec-mtpe-n3-u4897f07-mtp1207-think0`

**Prompts.** 40 of Phase S's 100: of each of its ten kinds, the four with the lowest order key among those whose response had at least 32 tokens in every arm of Phase S's judged run and of Phase T's run. `bench/w_prompts.py` writes `bench/prompts/w_prompts.jsonl` (sha256 `3192d0994b209b1220e1b49d7a8e3e22f4a8a4d27dc591065910a0e21d5c9fb1`).

**The build.** llama.cpp at Phase T's commit, built on the second host again for this phase; its record is `docs/builds/4897f0762-second-host-w.PROVENANCE.txt` (sha256 `2447b04a432049649c0f8da217511d514ad2c700f9581155a15c73af30706a75`).

**Schedule.** 4 rounds. A round is one session of four blocks, one for each clock pair, in the order of a row of the 4 x 4 Williams square, the rows shuffled; each block runs the seven arms once each, in one invocation of the runner. The four blocks of a round run the arms in the same order, so that what an arm's place in a block does to its rate is the same at every clock pair; the order is a row of a 7 x 7 Williams square, the rows shuffled, one row a round (seed 20270101). `analysis/w_predictions_output.md` lists all 16 blocks.

**A block** runs in a systemd unit of its own, filled in by `bench/w_units.py` from the schedule. Its root commands note and stop the daily package timers, remove the boot service's clock locks and set the block's; the driver runs as an ordinary account with `NoNewPrivileges`; whatever happens, the unit then removes the locks, and after the session's last block, or a block that did not succeed, restarts the boot service and starts the timers again. Before its checks a block waits, at most 5 minutes, for the load average to fall below 1, and before it is marked complete the driver runs the report's checks of it: a block the report would not count stops there. The units of a session start one after the other, so a stopped block ends the session. Before the pilot and each session a root timer is set which, after 8 hours, removes the locks, restarts the boot service and starts the timers whether or not a unit did; a driver does not start without it.

**Interference.** Phase T's rules, with the block's core and memory clocks in place of the memory clock's (more than half of 300 or more samples under load at other clocks stops the block; more than 1 % of a block's voids it) and the stop file `/var/tmp/qwen4w-stop`.

**The operator.** From the start of a session's first block to the end of its last, the operator's machine opens no SSH connection to the second host. Afterwards the operator's logs are read for this and `ACTIVITY.txt` in the session's directory says, on one line, `SSH connections to the second host from the driver's start to its end: N`; the report prints nothing without it, and a session with N above 0 does not count.

**What counts.** A request counts under Phase S's rules for a streamed request with one in flight, sent with its arm's thinking, with at least 32 predicted tokens and ended by itself or by the token cap, and with thinking off no reasoning text. An arm-run counts under Phase S's checks of one (the server's argv, build, libraries and warm-up, one request in flight, every prompt answered once) and records its block. An arm-run that crashed or left no record runs again in its block, up to 2 times; the first attempt that counts is the arm-run.

**Blocks and sessions that do not pass.** A block does not pass when the driver stopped it, an interference rule broke, its manifest or a retry's differs from Phase T's judged run's anywhere but where this phase's values go, its records do not give the kernel and NVIDIA driver above, its build, files or prompts are not the registered ones, a model file changed while it ran, its arms did not run in its order, its kernel log holds an Xid or could not be read, it lacks its completion mark or the card's state after it, its watcher's samples do not cover it from before its first server to its end or never show a server's own use of the card, its record does not name a load pilot that passes its control at its commit, or an arm has no counted arm-run. A round is read from its first session, by time, whose four blocks pass; a round with none is run again as a whole session. The report is given every session directory there is. Every session and every pilot is published.

**Load pilot.** Before the run, at the reference pair, each of the seven arms once with the run's argv and request bodies, sent the first 2 prompts of Phase H's file. Its control is Phase T's for these arms: the card at offsets 0 and 350 W before and after it, each depth-n server logging n_max n, each MTP arm accepting at least 0.341 at depth 1, 0.256 at depth 2, 0.191 at depth 3, and 0.143 at depth 4 (depth 3's floor times depth 3's over depth 2's, which Phase S did not give), each server's peak memory at least 512 MiB under the card's, no interference, a sample in which NVML's per-process reading gives a server of the run 50 % or more, and a median of other processes' cores over 60 s windows of at most 0.5. Phase S's rules on a failed pilot, a crash and a hang apply. Every block starts only from a passing pilot at its commit, or at an ancestor of it that differs in this file alone, and takes its CPU baseline from it.

**Comparisons.** 15: at each of the three pairs other than g1695m9501, depths 0, 1, 3 and 4 against depth 2 with thinking on, and depth 3 against depth 2 with thinking off. For each prompt and round, y is ln(r_d / r_2) at the pair less ln(r_d / r_2) at the reference pair, r the server's decode rate (predicted tokens over predicted time). The estimate is Phase H's over prompts and rounds, with 99.67 % intervals (two-sided, 0.05 over the 15). A prompt gives y for a round when all four of its requests count, and needs y in 3 of the 4 rounds; a comparison with more than 6 prompts short of that is not judged.

No comparison is judged until all four rounds are read.

| interval | verdict |
|---|---|
| entirely within 1 % of no change | not clearly changed |
| entirely above +1 % | changed, higher |
| entirely below -1 % | changed, lower |
| anything else | undecided |

**Known negative.** An arm and prompt with at least 12 of its 16 responses, counted or not, is judged, and differs when their texts are not all the same. More than 1 % of judged pairs differing: no comparison is judged.

**Also reported, with no verdict.** Each arm's rate at each pair; each depth's rate against depth 2's at each pair, with a 95 % interval; the depth with the highest rate at each pair, a point estimate that no test stands behind; and the card's power and temperature under load.

**What this does not control.** The known negative compares text, not time: a change of rate from something other than the clocks would read as theirs, and the rounds, the shuffled order of the clock pairs and the interference rules are what guard against it. On this card the 5001 MHz lock also puts it in another performance state (P3, not P2), so a change at 5001 MHz is the whole lock's, not the memory clock's alone.

**Predictions.** Guesses from Phase K's elasticities, measured on the study host; no verdict depends on them. With 4 rounds a change near 1 % may come out undecided.

1. At core 1200 MHz, memory 9501 MHz, thinking on, no speculation against depth 2 is changed, lower (about -1.7 %); depth 1 is not clearly changed (about -0.5 %); depth 3 is changed, higher (about +1.4 %).
2. At core 1200 MHz, memory 9501 MHz, depth 4 against depth 2 with thinking on, and depth 3 against depth 2 with thinking off, each has an estimated change above 0 %.
3. At both clock pairs with memory at 5001 MHz, thinking on, depth 3 and depth 4 against depth 2 each rise by no more than 1 % (the estimate).
4. Each arm's response to each prompt has the same text in every round and at every clock pair.

**Scoring.** Each prediction on its own. The first three are scored only when every comparison they name is judged. The fourth is wrong when the texts of any arm and prompt differ, and is not scored when none differs but an arm and prompt lacks one of its responses.

**What the README says.** For this host and these prompts: which comparisons changed and by how much, which did not clearly change and which stayed undecided, and the depth with the highest measured rate at each pair, said to be a point estimate. The README's recommended setting is not changed by this phase.

**Revision, 2027-01-02, the report only, while the sessions ran.** `analysis/w_report.py` put each block's `harness_tree_sha`, which the runner writes as an object, into a set, and would have stopped with a `TypeError` before printing anything. It now compares the field as text. In the same change the sessions table writes each reason on one line with its pipes escaped, and each line under "Arm-runs not counted" names its session. No comparison, rule or number of this section changed, and neither did the runner or the driver. At the time of the change the load pilot and session `w1_20270102_112728` had run and session `w1_20270102_153049` was running. No report of a session's rates had been printed and no file of a session that holds a rate had been opened; the change was checked on session `w1_20270102_112728`'s manifests, `env.txt`, watcher and card records, with arm records made by the tests. The second host's copy stays at commit 5131e62, so the sessions that remain run what the first ran.
