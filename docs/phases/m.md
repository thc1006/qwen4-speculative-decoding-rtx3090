# M: the MTP head of 2026-12-07

On 2026-12-07 Qwen published new weights for Qwen4-35B-A3B's MTP layer, and
unsloth published new GGUF files. Only the MTP layer differs. The new first
file of UD-IQ4_XS was built here from the old one: the bytes that hold the
layer's 30 tensors, and no other tensor, were replaced by the same range
fetched at unsloth's new revision, and the header is the same at both
revisions. The built file's sha256 is the one Hugging Face records for the new
revision's file, so the new file is the old one outside the MTP layer, byte
for byte ([record](../weights/UD-IQ4_XS-mtp1207.mtp_verify.json)). Phase M
ran both files on the #33778 build with Phase H's server, requests and 100
prompts: the old file without speculation and at depths 1 to 3, the new file
without speculation and at depths 1 to 5, in ten blocks. It ran at stock
clocks.

| depth | old file against no speculation | new file against no speculation | new head against old (98.33 %) | tokens a step, old file | tokens a step, new file |
|---|---|---|---|---|---|
| 1 | 1.3021 | 1.2849 | 0.9868 (0.9819 to 0.9917) | 1.815 | 1.793 |
| 2 | 1.3857 | 1.4338 | 1.0348 (1.0267 to 1.0428) | 2.278 | 2.368 |
| 3 | 1.3016 | 1.4523 | 1.1157 (1.1030 to 1.1286) | 2.466 | 2.785 |
| 4 | not run | 1.4399 | not run | not run | 3.085 |
| 5 | not run | 1.3938 | not run | not run | 3.303 |

Each file's ratios are to its own baseline. The old file's ratios and the
tokens a step are described, not judged; each of the new file's depths was
faster than no speculation, its 99 % interval above 1.01. The new head against
the old divides each new MTP arm's ratio to its baseline by the old arm's at
the same depth, prompt by prompt and block by block.

All 10,000 requests counted, and none crashed. Without speculation the two
files' ratio was 1.0003, its 90 % interval, 0.9994 to 1.0012, within 0.99 to
1.01, and the two baselines gave the same text for every prompt in every
block, so the known negative held. At depth 1 the new head ran at 0.9868 of
the old head's rate, 1.3 % slower, and was shown slower; at depths 2 and 3 it
ran at 1.0348 and 1.1157 times it and was shown faster.

Described, not judged: the new head's drafts were accepted less often than the
old head's at the first draft position and more often at every later one, at
each depth run with both heads, and the two heads gave the same text in all
3,000 request pairs.

Depth 3 had the highest estimate against no speculation, 1.4523, and depth 2
ran at 0.9873 of it. Phase A's rule takes the smallest depth not shown more
than 2 % slower than the one with the highest estimate. Depth 2's one-sided
upper bound against depth 3, 1.0026, is above 0.98, so depth 2 is not shown
more than 2 % slower and the rule chose it. Depth 1, at 0.8848 of depth 3, was
shown more than 2 % slower; depths 4 and 5, at 0.9915 and 0.9597, were not
shown more than 2 % slower either.

A post about the new weights, shared without a link, said that with them depth
2 is "the sweet spot" and that "3 or 4 are slower". On this card that is not
settled. Against depth 2, depth 3 ran at 1.0129, depth 4 at 1.0042 and depth 5
at 0.9721, and none was shown faster or slower (98.33 %: 0.9963 to 1.0297,
0.9785 to 1.0306 and 0.9398 to 1.0055); depth 2 did not have the highest
estimate. Weighted by tokens, depth 4 ran at 0.9755 of depth 2 (95 % bootstrap
over prompts: 0.9534 to 0.9971) and depth 2 had the highest figure
([estimator](../methods.md#how-the-measurements-are-made)). unsloth's [page for the
model](https://unsloth.ai/docs/models/qwen4), last updated 2026-12-08, says
"Draft depth 2 is the recommended default" and "Depth 3 and 4 were slower than
depth 2".

unsloth's notes for the new files put the gain at draft positions 2 and 3: on
one B200 with UD-Q4_K_XL and three draft tokens, the share of steps accepting
positions 1, 2 and 3 went from 0.87, 0.49 and 0.16 to 0.85, 0.68 and 0.54.
Here at depth 3 it went from 0.804, 0.469 and 0.193 to 0.776, 0.574 and 0.432:
down 0.028 at position 1 and up 0.105 and 0.239 at positions 2 and 3, so
unsloth's account held as registered (position 1 within 0.03 either way,
positions 2 and 3 up by more than 0.03). These are means over requests of each
request's shares; unsloth's figures may be pooled over steps.

Both comparisons, with the post and with unsloth, rest on one RTX 3090 with
UD-IQ4_XS, Phase H's 100 prompts, responses of up to 512 tokens, greedy
decoding with thinking on, and one session.

By kind of prompt (geometric means of per-request ratios, described, not
judged), the new file's rate against no speculation on code and maths rose at
every depth from 1 to 5, from 1.3819 and 1.3715 at depth 1 to 1.9254 and
1.8574 at depth 5. On brainstorming, creative writing and general questions it
was highest at depth 2, 1.2562, 1.2619 and 1.2657, and fell to 1.0978, 1.0936
and 1.1066 at depth 5. Depth 3 over depth 2 was 1.1032 on code and 1.0748 on
maths, and 0.9781, 0.9801 and 0.9589 on those three kinds.

Described, not judged: the old file's baseline and depths 1 and 2 are Phase
H's arms, and against Phase H's run of each they ran at 0.9999, 0.9994 and
0.9999, each 95 % interval containing 1.

Predictions 1, 2, 4, 5 and 8 hit; in prediction 2, the old file's depths 1 and
2 round to Phase H's 1.30 and 1.39. Prediction 3 missed because depth 1's
ratio rounds to 1.28, not the 1.29 predicted; depths 2 and 3 were in their
ranges. Prediction 6 missed because depth 3 was not shown faster than depth 2.
Prediction 7 missed because the share accepting position 1 fell by 0.028,
within the 0.03 by which the account holds there, where the smoke test had
given a fall of 0.077; the account held at all three positions.

Later phases use the new file at depth 2, for one request at a time, with
thinking on, on prompts below 65,536 tokens, on the #33778 build: the new file
at depth 2 against the old file at depth 2 was 1.0348 (95 %: 1.0282 to
1.0413), not shown slower. Requests of 65,536 tokens or more, and phases with
thinking off or requests in flight, stayed on the old file at depth 1 after
Phase M, because at depth 1 the new head was shown slower, with the guard on
the old file's side, on these prompts; long prompts, thinking off and requests
in flight were not measured in Phase M. Phase I's registration was then
revised, before any measured Phase I data, to run on the new file. Phase J
later moved requests of 65,536 tokens or more to the new file at depth 2
([J](j.md#j-the-old-file-at-depth-1-against-the-new-file-at-long-context)). Phase
R later moved thinking off, and two and four requests in flight, to the new
file at depth 2 ([report](../../analysis/r_report_r1_20261227_091754.md)). Phases N,
P, Q and R ran upstream 4897f0762, which holds #33778; of these four, only R
changed a setting. Both files are kept on disk.

These rates were measured at stock clocks, so they are not comparable with
Phases A to F. [Verdicts and
caveats](../../PREREGISTRATION.md#phase-m-results-2026-12-11),
[report](../../analysis/m_report_m1_20261210_164550.md), [raw
data](../../results/m1_20261210_164550).
