# What to run

One RTX 3090 at stock clocks, upstream llama.cpp 4897f0762, and unsloth's
UD-IQ4_XS of Qwen4-35B-A3B at Hugging Face revision `9bf17588`, both files.
Its first file holds Qwen's MTP layer of 2026-12-07; revision `85a51187` has
files of the same names with the older layer
([hashes](host.md#host-build-and-weights)).

These arguments, from Phase Q's own command lines, start a server for one
request at a time with MTP at the depth chosen. llama.cpp's default draft
depth is 3, so `--spec-draft-n-max 2` is needed:

```sh
llama-server -m Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  -ngl 999 -c 16384 -fa on -ctk q8_0 -ctv q8_0 -ctkd f16 -ctvd f16 \
  --jinja --load-mode none -ot per_layer_token_embd=CPU --parallel 1 -t 8 -tb 8 \
  --spec-type draft-mtp --spec-draft-n-max 2 --spec-draft-n-min 1
```

The card held at most 20,263 of its 24,123 MiB in Q's run (context 16,384),
and 23,405 in J's (context 114,688, f16); in V's, with four requests in flight
and a context of 65,536, 21,399. Letters in brackets name the phase a figure
comes from. Not every phase ran this build or these clocks: B, D, E and L2 ran
on a274a3948 with the card overclocked, so their tok/s do not compare with
Q's; J, K and M ran on a274a3948 with #33778, at stock clocks.

| choice | setting | measured |
|---|---|---|
| speculation | MTP, draft depth 2, greedy drafts, thinking on | 1.43 times the decode rate without speculation, both at the file's default sampling (Q) and with greedy decoding (M), each a mean over prompts; 1.47 on 100 prompts not used to choose the depth (S). In Q, over all the tokens at the first seed: 126 tok/s without MTP and 169 with, 1.34 times |
| prompts of 65,536 tokens or more | the same depth, with `-ctk f16 -ctv f16 -c 114688` | decoding 1.45 times as fast at both 65,536 and 113,664 tokens (J). In J, MTP made the prompt take longer, so end to end a request would gain only on a long response, below |
| thinking off, temperature 0 | the same depth | 1.51 times as fast as without speculation (R), and 1.51 on prompts not used to choose the depth (S) |
| two or four requests in flight, temperature 0 | the same depth, with `--parallel 2 -c 32768` or `--parallel 4 -c 65536` | with thinking on, the full server 1.22 and 1.19 times as fast as without speculation (R), and 1.22 and 1.18 on prompts not used to choose the depth (V); with it off, 1.26 and 1.19, on prompts that chose it (V) |
| truncated drafts | leave `--spec-draft-p-min` at 0 | every truncated setting 6 to 32 % slower than depth 1 (E) |
| other speculation | none (tried on MT-Bench's first turns only) | `ngram-cache` 0.73 times as fast as no speculation; a Qwen3.5-0.8B draft model 0.51; MTP at depth 7, 0.88, and at depth 8, 0.84; `ngram-mod` and `ngram-map-k4v` drafted almost nothing (D); repetitive text such as code editing was not tried |
| n-gram table | `--load-mode none`, about 12 GiB of RAM | tg128 134.13 tok/s against 118.19 with the default on-demand reads (L2, llama-bench) |
| K/V type at long context | f16 | at 131,072 tokens, f16 kept 0.80 of its empty-cache rate, q8_0 0.48 (B, on a274a3948, before #33682 changed q8_0's decode; not compared on 4897f0762) |
| power limit | 420 W, or 350 W | depth 2 at 350 W: 0.995 of its rate at 420 W, 0.94 of its energy per token, the board's reading alone (K) |
| clocks | stock | in a diagnostic replay of prompt processing alone, on a274a3948 without speculation (synthetic prompts and seven of MT-Bench's), 44 of 821 requests crashed with +100 MHz and +800 MT/s, none of 9,147 with both offsets at 0 ([crashes](crashes.md#the-crashes)) |

On prompts of 65,536 tokens or more, with no prompt reused, a request would
come out ahead end to end only with a response of about 580 tokens or more at
65,536, or 1,050 or more at 113,664 (computed, not run); at `-c 114688` a
prompt of 113,664 tokens leaves room for 1,024. J's build lacks #33702, which
4897f0762 holds. Its description says that before the change prompt processing
was 9 to 10 % slower with MTP than without, and that the change narrowed the
gap. This was not measured again ([limits](limitations.md#what-these-results-do-not-cover)).

With thinking off one request at a time, and with thinking on with two or four
in flight, depth 1 with either MTP layer was shown more than 2 % slower than
the new layer at depth 2 (R). With thinking off in flight, depth 1 with the
new layer was also shown more than 2 % slower than depth 2 (V). With thinking
on and two or four in flight, with or without MTP, only 0 to 2 of 100 prompts
got the same response in every block as they got one at a time (P).

R's figures are for temperature 0, prompts of Phase H's kind and responses of
up to 2,048 tokens, and S's and V's for the same on other prompts from the
same sources. Numbers in flight other than one, two and four were not
measured, and nothing is recommended for them. The command sets no
temperature, so the server samples at the file's default unless a request sets
`temperature` to 0. The runs of Q, R, S and V also passed `--no-cache-prompt
-cram 0`, so their figures are with the prompt cache off.
