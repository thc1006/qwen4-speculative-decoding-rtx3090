# Qwen4-35B-A3B on one RTX 3090 with llama.cpp

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25672528.svg)](https://doi.org/10.5281/zenodo.25672528)

How fast Qwen4-35B-A3B generates text on a single 24 GB RTX 3090 under
llama.cpp, and which settings change that speed. Each experiment, called a
phase, was written into [PREREGISTRATION.md](PREREGISTRATION.md) and committed
before it ran. The run records and the scripts that compute the reports from
them are in this repository.

To cite it, use the DOI
[10.5281/zenodo.25672528](https://doi.org/10.5281/zenodo.25672528), which
resolves to the newest archived release, and state the release version, as
[CITATION.cff](CITATION.cff) asks.

**Phases L1 to F ran with the card overclocked** (+100 MHz graphics, +800 MT/s
memory). Phases G, H, M, I, J, K, N, P, Q, R, S, T and V ran at stock clocks.
Do not compare rates across the two groups.

**Status, 2027-01-01:** phases L1 to L3, A, its replication A2, B, D, E, F, G,
H, M, I, J, K, N, P, Q, R, S, T and V have run.

## What it found

MTP (multi-token prediction) is speculative decoding with a small head inside
the model: it drafts up to a set number of tokens, the draft depth, and the
model checks them in one pass.

**At stock clocks and 420 W, with Qwen's MTP layer of 2026-12-07 at depth 2,
one request at a time and thinking on, responses decoded 1.43 to 1.47 times as
fast as without speculation, averaged over prompts.**

<a href="docs/figures/headline.svg">
<picture>
  <source media="(max-width: 600px), (min-width: 768px) and (max-width: 900px)" srcset="docs/figures/headline_narrow.svg">
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/headline_dark.svg">
  <img alt="With one request at a time, Qwen4 decoded 1.4 to 1.5 times as fast with MTP as without speculation. Estimates with MTP at depth 2: one request at a time, 1.43 to 1.47 with thinking on and 1.51 with it off; with the server full and thinking on, 1.22 at two requests in flight and 1.18 to 1.19 at four; with thinking off, 1.26 at two and 1.19 at four." src="docs/figures/headline.svg" width="838">
</picture>
</a>

Each line in the figure compares MTP at depth 2, with Qwen's MTP layer of
2026-12-07, against no speculation within one run, so two lines from different
runs are not a test of one against the other. Where a later phase measured a
setup again, the figure draws it once. The lines for one request at a time
with thinking on differ in response length, sampling, llama.cpp build, prompt
length and prompts, and [the numbers](docs/figures/numbers.md) list each with
its phase; Phase S's prompts are 100 that were not used to choose the depth. A
rate is a response's tokens over its decode time, prompt processing left out,
and each prompt weighs the same. With requests in flight it is the whole
server's rate while it was full, and its interval, which covers only variation
between repeats of the same prompts, is narrow for that reason. Intervals are
at 98.33 to 99.58 %. See also [the findings in full](docs/findings.md).

Weighted by tokens instead of by prompt the gain is smaller: in Phase Q, at
the file's default sampling, 126 tok/s without MTP and 169 with it, 1.34
times.

In these results, "shown" means that a phase's registered test passed, and
"not shown" does not mean equal. Intervals are corrected within one question,
not across questions or phases.

- **With thinking off, and with two or four requests in flight, the setting is
  the new MTP layer at depth 2.** Phase R chose it for thinking off with one
  request at a time, and for two and four in flight with thinking on. Against
  no speculation it measured 1.51 times the rate with thinking off, over 92 of
  the 100 prompts, and, with thinking on and the server full, 1.22 times at
  two requests in flight and 1.19 at four. Depth 1, with either MTP layer, was
  shown more than 2 % slower than depth 2 in all three cases. Depth 3,
  llama.cpp's default, was not in that run; Phases S and V ran it on other
  prompts ([draft depth](#draft-depth)). For thinking off with two or four in
  flight, which R did not run, Phase V's prompts chose depth 2, a choice not
  tested on others: 1.26 and 1.19 times no speculation. These are for
  temperature 0, prompts of Phase H's kind and responses of up to 2,048
  tokens. Other numbers in flight were not measured. [R](docs/phases/r.md),
  [V](docs/phases/v.md)
- **On long prompts MTP at depth 2 decodes faster but takes longer to read the
  prompt.** At 65,536 and 113,664 tokens it decoded 1.45 times as fast as
  without speculation, and the prompt took 1.09 and 1.10 times as long. By
  calculation, with no prompt reused, a request finishes sooner with MTP only
  if its response is at least about 580 tokens at the first length or 1,050 at
  the second. `-c 114688` leaves room for 1,024 after the longer prompt. Phase
  J's build lacks llama.cpp
  [#33702](https://github.com/ggml-org/llama.cpp/pull/33702). Its description
  says that before the change prompt processing was 9 to 10 % slower with MTP
  than without, and that the change narrowed the gap. These figures were not
  measured again. [J](docs/phases/j.md)
- **Qwen4's file decoded slower than Qwen3.6's** on one build, at 0.76 of
  Qwen3.6's rate without speculation and 0.72 with MTP at depth 2. The two
  files are quantised differently, and each rate is over the model's own
  responses. [N](docs/phases/n.md)

### Draft depth

For one request at a time with thinking on the choice is depth 2. On Phase H's
prompts, with responses of up to 512 tokens, Qwen's MTP layer of 2026-12-07
was faster than the older one at depths 2 and 3 and slower at depth 1. Depth 3
has the higher estimate, 1.45 against 1.43; the rule fixed before the run
takes the smallest depth not shown more than 2 % slower than the fastest, and
that is 2. llama.cpp's default depth is 3, so it has to be set.
[M](docs/phases/m.md)

<a href="docs/figures/depth.svg">
<picture>
  <source media="(max-width: 600px), (min-width: 768px) and (max-width: 900px)" srcset="docs/figures/depth_narrow.svg">
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/depth_dark.svg">
  <img alt="On average, drafting beyond 2 tokens added little, or lost speed; code and maths prompts still gained up to depth 5, and some others gained a little up to depth 3 or 4. Decode rate over no speculation by MTP draft depth: new MTP layer, depths 1 to 5: 1.28, 1.43, 1.45, 1.44, 1.39. Older layer, depths 1 to 3: 1.30, 1.39, 1.30." src="docs/figures/depth.svg" width="838">
</picture>
</a>

Phase M: 100 prompts, responses of up to 512 tokens, 99 % intervals.

The choice was made and then measured on the same 100 prompts. Phase S ran
depths 1, 2 and 3 on 100 others. With one request at a time depth 2 is borne
out on them, thinking on and off: depth 1 was shown more than 2 % slower than
depth 2, and depth 2 was not shown more than 2 % slower than depth 3. With
thinking on, depth 2 was also shown to lose no more than 2 % to depth 3. With
thinking off that was not shown, and depth 3's estimate was higher, 1.54
against 1.51 times no speculation. With two and four requests in flight Phase
S made no decision, and the setting stayed. [S](docs/phases/s.md)

Phase T repeated only the conditions with one request at a time. On a second
host (bare metal, its RTX 3090 at 350 W), the same rule on the same prompts
also gave depth 2 with thinking on, and depth 2 was shown not more than 2 %
slower than depth 3. On a second host (bare metal, its RTX 3090 at 350 W), the
same rule on the same prompts also gave depth 2 with thinking off; whether
depth 2 is within 2 % of depth 3 was not shown there. [T](docs/phases/t.md)

Phase V ran the same depths with two and four requests in flight on 100 more
prompts. Unlike Phase S, it left nothing out for responses that repeated
themselves, a rule changed after Phase S's data had been read. With thinking
on depth 2 is borne out at two and at four: depth 1 was shown more than 2 %
slower than depth 2, depth 2 was shown not more than 2 % slower than depth 3,
and depth 2 ran 1.22 and 1.18 times as fast as no speculation. With thinking
off these prompts chose it, a choice not tested on others. At four in flight
with thinking off depth 3's estimate was higher, 1.21 against 1.19 times no
speculation, and depth 2 was not shown to be within 2 % of it.
[V](docs/phases/v.md)

### Power limit

At 350 W, depth 2 kept 0.995 of its rate at 420 W and used 0.94 of the energy
per token; at 220 W, 0.89 and 0.67. At every limit it was faster than no
speculation and took less energy per token, 0.76 times as much at 420 W. The
energy is the board's alone, read from NVML with no external meter, in one
session. [K](docs/phases/k.md)

<a href="docs/figures/power.svg">
<picture>
  <source media="(max-width: 600px), (min-width: 768px) and (max-width: 900px)" srcset="docs/figures/power_narrow.svg">
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/power_dark.svg">
  <img alt="At a 220 W limit, about a tenth slower and a third less energy per token than at 420 W. Two line charts over power limits of 220 to 420 W, each value relative to 420 W, one request at a time with thinking on and responses up to 512 tokens. At 220 W, decode rate is 0.89 with MTP at depth 2 and 0.90 without speculation; board energy per token is 0.67 and 0.69." src="docs/figures/power.svg" width="838">
</picture>
</a>

Phase K, 99.69 % intervals.

## What to run

One RTX 3090 at stock clocks, upstream llama.cpp 4897f0762, and unsloth's
UD-IQ4_XS of Qwen4-35B-A3B at Hugging Face revision `9bf17588`, both files.
The first holds Qwen's MTP layer of 2026-12-07; revision `85a51187` has files
of the same names with the older layer. This command serves one request at a
time, with Phase Q's model and draft settings. llama.cpp's default draft depth
is 3, so it sets 2:

```sh
llama-server -m Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  -ngl 999 -c 16384 -fa on -ctk q8_0 -ctv q8_0 -ctkd f16 -ctvd f16 \
  --jinja --load-mode none -ot per_layer_token_embd=CPU --parallel 1 -t 8 -tb 8 \
  --spec-type draft-mtp --spec-draft-n-max 2 --spec-draft-n-min 1
```

`--load-mode none` copies the model's per-layer n-gram table into memory,
about 12 GiB of RAM. The command sets no temperature, so a request that sets
none is sampled at the model file's defaults. Q's servers also ran with the
prompt cache off (`--no-cache-prompt -cram 0`), which the command does not
pass.

| case | setting | phase |
|---|---|---|
| one request at a time, thinking on | as above | M, Q, S |
| thinking off, temperature 0 | as above | R, S |
| two or four requests in flight, temperature 0 | `--parallel 2 -c 32768` or `--parallel 4 -c 65536` | R, V |
| prompts of 65,536 tokens or more | `-ctk f16 -ctv f16 -c 114688`; short responses finish sooner without MTP (see above) | J |
| power limit | 420 W, or 350 W for less energy per token | K |

The card held at most 20,263 of its 24,123 MiB at a context of 16,384 (Q),
23,405 at 114,688 (J) and 21,399 with four requests in flight at 65,536 (V).
M, J and K ran on a274a3948 with
[#33778](https://github.com/ggml-org/llama.cpp/pull/33778), Q, R, S and V on
4897f0762. S and V tested depth 2 on prompts not used to choose it: it held
with one request at a time (S) and, with thinking on, with two and four in
flight (V); with thinking off in flight, V's prompts chose it. [The full
table](docs/settings.md) has the other settings, some tried only with the card
overclocked.

## The crashes

In the llama-server phases up to F, all run overclocked, 18 to 36 % of runs
ended in a GPU hang (Xid 109) while processing a prompt. A run here is one
setting over the 40 prompts once. In a later replay of prompts alone, 44 of
821 requests crashed with the clock offsets and none of 9,147 without them.
Phases G, H, M, I, J, K, N, P, Q, R, S, T and V, at stock clocks, had no
crash. Which of the two offsets matters is not known. [The
crashes](docs/crashes.md).

## What these results do not cover

- Two RTX 3090 cards, in two hosts. Every phase but T ran in one virtual
  machine; Phase T ran Phase S's single-request conditions on a second,
  bare-metal host. No other GPU.
- Other work ran on the first host beside some phases, including a shell loop
  from another project during Phases L1 to D3; the
  [appendix](PREREGISTRATION.md#appendix-2026-12-22-builds-files-and-clock-states-across-phases)
  and the phases' errata say what. On the second host, in Phase T, NVML's
  per-process reading gave a process not of the run 10 % or more of the card's
  shader, encoder or decoder time in 233 of 13,415 samples, 38 of them while a
  server of the run had 10 % or more too.
- Each phase's comparisons ran in one session. Phase A was repeated whole a
  day later and agreed within 0.001. Phase P ran one of Phase N's comparisons
  again, and Phase R three of Phase P's; they agreed within 0.007 and 0.003.
  Phase T ran Phase S's ten comparisons with one request at a time again on
  the second host; they agreed within 0.020.
- The prompts are MT-Bench's 40 first turns, three sets of 100 from dolly,
  GSM8K and HumanEval, and eight long documents. Phases H, M, I, K, N, P, Q
  and R all ran the first set (36 to 774 tokens long, median 74), Phases S and
  T the second and Phase V the third. Only the draft depth, at temperature 0,
  was tested on prompts held out.
- In Phase Q, which sampled at the model file's defaults, the settings
  compared sent each prompt with one seed, and each setting gave it the same
  response in every block. Its intervals therefore cover timing and the choice
  of prompts, not what another seed would give.
- Within a response MTP was fastest at the start, so prompts with shorter
  responses may show a larger gain; Phases M and K cannot separate this from
  the kind of prompt.
- MTP changed the generated text, so the rates compare different responses.
  Only Phases N, P, R and S graded any of it, and no verdict reads the grades.
- For Phases L1 to B, the order of registration and run rests on commit times
  set on the author's machine. From Phase D on, each registration was merged
  on GitHub before its first run. Phase S's note on why it ran again was
  merged after its second run.

[The full list](docs/limitations.md).

## How to recompute

No GPU is needed to recompute a report from its run records. Clone the whole
history, then, for Phase S:

```sh
git clone https://github.com/thc1006/qwen4-speculative-decoding-rtx3090
cd qwen4-speculative-decoding-rtx3090
python3 analysis/s_report.py results/s1_20261229_032951 |
  diff - analysis/s_report_s1_20261229_032951.md
```

The one line it shows says that `bench/retest_runner.py` has changed since
Phase S ran; the rest of the report matches. The script uses only the standard
library and git, and was run here with Python 3.13. See [every report's
command](docs/reproduce.md) and what running a phase again needs.

<a id="continuous-integration"></a>
[CI](docs/ci.md) runs the tests without a GPU.

<a id="the-order-of-registrations-and-runs"></a>

## How the measurements are made

In the llama-server phases each setting ran its own server, in rounds whose
order alternates, cycles or is random, so that drift over a session falls on
every setting alike. Requests used temperature 0 and seed 42, except Phase
Q's, most of which used the model file's sampling. See [server settings,
estimator, intervals and the times of every registration and
run](docs/methods.md).

## Phases

Listed in the order they ran; A2, a repeat of A, shares A's row.

**With the card overclocked.** Their rates do not compare with those of the
later phases; the results are on their pages.

| phase | question |
|---|---|
| <a id="l1-baseline-no-speculation"></a><a id="phase-l1"></a><a id="l1-results"></a>[L1](docs/phases/l1.md) | How fast is plain decoding, and what moves it? |
| <a id="l2-where-the-n-gram-table-is-read-from"></a><a id="l2-results"></a>[L2](docs/phases/l2.md) | Does it matter how the n-gram table is read? |
| <a id="l3-can-other-work-share-the-host"></a><a id="l3-results"></a>[L3](docs/phases/l3.md) | Can other work run on spare CPU cores during a measurement? |
| <a id="a-mtp-speculative-decoding-by-draft-depth"></a><a id="phase-a-results"></a>[A, A2](docs/phases/a.md) | How much faster is MTP, and at which draft depth? |
| <a id="b-decode-by-context-depth-and-kv-cache-type"></a><a id="phase-b-results"></a>[B](docs/phases/b.md) | How much does decoding slow with a long context, by K/V type? |
| <a id="d-qwen36s-speculation-conditions-run-on-qwen4"></a><a id="phase-d-results"></a>[D](docs/phases/d.md) | Does speculation lose on Qwen4 where it lost on Qwen3.6? |
| <a id="e-truncating-mtp-drafts-with-p_min"></a>[E](docs/phases/e.md) | Does truncating MTP drafts beat depth 1? |
| <a id="f-cuda-graphs-and-truncated-mtp-drafts"></a>[F](docs/phases/f.md) | Where does a truncated draft lose its time? |

**At stock clocks.**

| phase | question | answer |
|---|---|---|
| <a id="g-mtp-at-long-context"></a><a id="phase-g-results"></a>[G](docs/phases/g.md) | Does MTP's gain change with prompt length? | No change was shown. |
| <a id="h-33778-and-the-draft-depth-on-new-prompts"></a>[H](docs/phases/h.md) | Does llama.cpp's #33778 change MTP, and which depth? | Depth 2 ran about 1 % faster with it; depth 2 is chosen. |
| <a id="m-the-mtp-head-of-2026-12-07"></a>[M](docs/phases/m.md) | Use Qwen's MTP layer of 2026-12-07, and at which depth? | Yes, at depth 2. |
| <a id="i-mtp-depth-on-responses-of-up-to-2048-tokens"></a>[I](docs/phases/i.md) | Does depth 2 hold for responses of up to 2,048 tokens? | Yes. |
| <a id="j-the-old-file-at-depth-1-against-the-new-file-at-long-context"></a>[J](docs/phases/j.md) | Which setting for prompts of 65,536 tokens or more? | The new layer at depth 2. |
| <a id="k-the-power-limit-decode-rate-and-board-energy"></a>[K](docs/phases/k.md) | Does depth 2 hold under a power limit? | Yes, from 420 down to 220 W. On energy at 420 W, correcting for the five limits would give depth 1. |
| <a id="n-qwen4-against-qwen36-on-one-build"></a>[N](docs/phases/n.md) | How does Qwen4's file compare with Qwen3.6's? | Qwen4's file decodes slower. |
| <a id="p-thinking-off-and-requests-in-flight-on-phase-ns-build"></a>[P](docs/phases/p.md) | What is MTP's gain with thinking off, and with requests in flight? | Larger with thinking off; smaller in flight, where MTP is still faster. |
| <a id="q-mtp-at-the-files-default-sampling-on-phase-ns-build"></a>[Q](docs/phases/q.md) | Which setting at the file's default sampling? | Depth 2 with greedy drafts stays. |
| <a id="r-thinking-off-and-two-and-four-requests-in-flight-at-stock-clocks"></a>[R](docs/phases/r.md) | Which setting for thinking off, and for two and four requests in flight? | The new layer at depth 2. |
| <a id="s-the-draft-depth-on-100-prompts-not-used-to-choose-it"></a>[S](docs/phases/s.md) | Does depth 2 hold on prompts not used to choose it? | Yes, with one request at a time. With two and four in flight: not decided. |
| <a id="t-phase-ss-single-request-conditions-on-a-second-host"></a>[T](docs/phases/t.md) | Does a second host give the same depth? | Yes, with one request at a time. |
| <a id="v-the-draft-depth-with-two-and-four-requests-in-flight"></a>[V](docs/phases/v.md) | Does depth 2 hold with two and four requests in flight? | Yes, with thinking on; with thinking off these prompts chose it. |

## Upstream llama.cpp

The llama.cpp issues and pull requests that bear on these results, with the
state of each on 2026-12-26, are in [the table](docs/upstream.md).

## Host, build and weights

The GPU and Host rows describe the first host.

| part | detail |
|---|---|
| GPU | RTX 3090 24 GB, driver 610.43.02, power limit 420 W unless a phase set it |
| Host | KVM guest, 12 vCPUs of an i9-13900, 31 GiB RAM, Debian 13 |
| Second host (T) | bare metal, i9-13900K, RTX 3090 at 350 W, driver 580.196.07 |
| llama.cpp | a274a3948 (L1 to H); with #33778 (H, M, I, J, K); upstream 4897f0762 (N, P, Q, R, S, T, V) |
| Weights | `unsloth/Qwen4-35B-A3B-GGUF`, UD-IQ4_XS: 20.5 GB on the card and an 11.5 GB n-gram table read by the CPU |

<a id="other-measurements"></a>[Revisions, hashes, compiler and CPU
pinning](docs/host.md). Earlier work on
[Qwen3.6](https://github.com/thc1006/qwen3.6-speculative-decoding-rtx3090) and
[Qwen3.8](https://github.com/thc1006/qwen3.8-speculative-decoding-rtx3090),
and [other people's measurements of Qwen4](docs/related.md), used other
builds, models or clocks, so their rates do not compare with these.

## Licence

Code: MIT ([LICENSE](LICENSE)). Measurement data: CC0 1.0
([DATA_LICENSE](DATA_LICENSE)). The tokenizer port in `bench/g_prompts.py` follows
llama.cpp's code: MIT, The ggml authors ([notice](LICENSES/llama.cpp-MIT.txt)).
The letter shapes in the figures (`analysis/figure_glyphs.json`): DejaVu Sans
([notice](LICENSES/DejaVu-fonts.txt)).
The books in `bench/g_sources/` are Project Gutenberg eBooks, with their
licence in each file. MT-Bench's question file in `bench/prompts/`:
Apache-2.0, from FastChat ([source note](bench/prompts/MT_BENCH_SOURCE.txt)).
Phase H's prompts in `bench/prompts/h_prompts.jsonl`, Phase S's in
`bench/prompts/s_prompts.jsonl` and Phase V's in
`bench/prompts/v_prompts.jsonl`: CC BY-SA 3.0 for the lines from
databricks-dolly-15k, MIT for those from GSM8K and HumanEval (source notes
for [H](bench/prompts/H_PROMPTS_SOURCE.txt),
[S](bench/prompts/S_PROMPTS_SOURCE.txt) and
[V](bench/prompts/V_PROMPTS_SOURCE.txt)).
