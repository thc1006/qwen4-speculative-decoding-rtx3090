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
