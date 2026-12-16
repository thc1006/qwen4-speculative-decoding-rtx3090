# Phase N, n1_20261217_000000: 72 of 72 requests counted

## Requests
- requests with no counted attempt after both retry rounds: 0
- prompts left out for a counted request with fewer than 32 tokens or an end other than length or stop: none

## Crashes

By arm and class (as counted):
- baseline-u4897f07-qwen36: P 0, D 0, O 0, unreadable (baseline) 0
- spec-mtpe-n2-u4897f07-qwen36: P 0, D 0, O 0, unreadable (baseline) 0
- spec-mtpe-n3-u4897f07-qwen36: P 0, D 0, O 0, unreadable (baseline) 0
- baseline-u4897f07-mtp1207: P 0, D 0, O 0, unreadable (baseline) 0
- spec-mtpe-n2-u4897f07-mtp1207: P 0, D 0, O 0, unreadable (baseline) 0
- spec-mtpe-n3-u4897f07-mtp1207: P 0, D 0, O 0, unreadable (baseline) 0

### The crash rule (D and O crashes, weighted by the prompt tokens sent, each MTP arm against its own model's baseline)
- spec-mtpe-n2-u4897f07-qwen36 against baseline-u4897f07-qwen36: 0 own crashes against the baseline's 0; tokens 180 against 180 (share 0.5000); p 1.0000: not failing
- spec-mtpe-n3-u4897f07-qwen36 against baseline-u4897f07-qwen36: 0 own crashes against the baseline's 0; tokens 180 against 180 (share 0.5000); p 1.0000: not failing
- spec-mtpe-n2-u4897f07-mtp1207 against baseline-u4897f07-mtp1207: 0 own crashes against the baseline's 0; tokens 180 against 180 (share 0.5000); p 1.0000: not failing
- spec-mtpe-n3-u4897f07-mtp1207 against baseline-u4897f07-mtp1207: 0 own crashes against the baseline's 0; tokens 180 against 180 (share 0.5000); p 1.0000: not failing

Every Xid line in kernel.log: kernel.log not read

## The known negative
- holds: 0 of 12 judged pairs of arm and prompt differ between blocks (at most 1 % of those judged may); pairs not judged (fewer than 5 blocks counted) by arm: baseline-u4897f07-qwen36 0, spec-mtpe-n2-u4897f07-qwen36 0, spec-mtpe-n3-u4897f07-qwen36 0, baseline-u4897f07-mtp1207 0, spec-mtpe-n2-u4897f07-mtp1207 0, spec-mtpe-n3-u4897f07-mtp1207 0

## The families
| comparison | prompts | blocks | ratio | interval | df | verdict |
|---|---|---|---|---|---|---|
| Q1: baseline-u4897f07-mtp1207 against baseline-u4897f07-qwen36 | 2 | 6 | 1.0989 | 1.0938 to 1.1041 (95.00 %) | 5.0 | faster |
| Q2: spec-mtpe-n2-u4897f07-qwen36 against baseline-u4897f07-qwen36 | 2 | 6 | 4.0631 | 4.0469 to 4.0795 (98.75 %) | 5.0 | faster |
| Q2: spec-mtpe-n3-u4897f07-qwen36 against baseline-u4897f07-qwen36 | 2 | 6 | 5.2465 | 5.2133 to 5.2799 (98.75 %) | 5.0 | faster |
| Q2: spec-mtpe-n2-u4897f07-mtp1207 against baseline-u4897f07-mtp1207 | 2 | 6 | 4.0665 | 4.0445 to 4.0887 (98.75 %) | 4.8 | faster |
| Q2: spec-mtpe-n3-u4897f07-mtp1207 against baseline-u4897f07-mtp1207 | 2 | 6 | 5.2552 | 5.2188 to 5.2919 (98.75 %) | 5.0 | faster |
| the choice: spec-mtpe-n2-u4897f07-qwen36 against spec-mtpe-n3-u4897f07-qwen36 | 2 | 6 | 0.7745 | 0.7724 to 0.7766 (95.00 %) | 5.0 | depth 2 more than 2 % slower |
| the choice: spec-mtpe-n2-u4897f07-mtp1207 against spec-mtpe-n3-u4897f07-mtp1207 | 2 | 6 | 0.7738 | 0.7710 to 0.7766 (95.00 %) | 4.8 | depth 2 more than 2 % slower |
| Q3: spec-mtpe-n3-u4897f07-mtp1207 against spec-mtpe-n3-u4897f07-qwen36 | 2 | 6 | 1.1007 | 1.0960 to 1.1055 (95.00 %) | 5.0 | faster |
| Q4: spec-mtpe-n3-u4897f07-mtp1207 over baseline-u4897f07-mtp1207 against spec-mtpe-n3-u4897f07-qwen36 over baseline-u4897f07-qwen36 | 2 | 6 | 1.0017 | 0.9931 to 1.0103 (95.00 %) | 5.0 | not shown |

## Each model's setting (Phase A's rule, n_predictions' `choose`)
- Qwen3.6: eligible depths 2, 3; the choice depth 2 more than 2 % slower; setting MTP at depth 3
- Qwen4: eligible depths 2, 3; the choice depth 2 more than 2 % slower; setting MTP at depth 3
- Q1 and Q3 together: faster
- Q3 is read with this in mind: each model's setting is chosen on this run's data, which favours the arm chosen
- Q4 is read with this in mind: the depths compared were chosen on this run's data, which favours each model's gain; it compares these two files' MTP layers, which unsloth quantised differently, not the two models' heads at equal precision

## Decision (none: every outcome leaves later phases' settings as they are)
- the README says: Qwen4's file decodes faster than Qwen3.6's on this host and build, both without speculation and at their settings
- the README says: Qwen4 on this build: depth 2 faster against no speculation, setting MTP at depth 3, reported beside Phases M and I as a result on another build
- the README says: Qwen3.6's gains: depth 2 4.0631 (faster); depth 3 5.2465 (faster); its setting MTP at depth 3
- the README says: Q4, a statement about these files' MTP layers: Qwen4's gain not shown (1.0017)

## Predictions
- 1, the known negative holds: correct: 0 of 12 judged pairs of arm and prompt differ, at most 0.12 allowed
- 2, Q2, Qwen4: depth 2 more than 1 % faster: correct (lower end 4.0445); 4.0665 rounds to 4.07, outside 1.39 to 1.49: wrong; depth 3 more than 1 % faster: correct (lower end 5.2188); 5.2552 rounds to 5.26, outside 1.30 to 1.62: wrong
- 3, Qwen4's depth 2 over depth 3: 0.7738 rounds to 0.77, outside 0.92 to 1.07: wrong
- 4, Q2, Qwen3.6: depth 2 more than 1 % faster: correct (lower end 4.0469); 4.0631 rounds to 4.06, outside 1.13 to 1.45: wrong
- 5, Q4 with both settings at depth 2: not scored: the settings are not both depth 2 (Qwen4 MTP at depth 3, Qwen3.6 MTP at depth 3)
- 6, Q1 and Q3: nothing to score: no direction is predicted

## Described, not judged

### Pooled beside per prompt (each arm's tokens over its decode time summed over the comparison's pairs)
- Q1: baseline-u4897f07-mtp1207 against baseline-u4897f07-qwen36: per prompt 1.0989, pooled 1.0989 over 12 request pairs
- Q2: spec-mtpe-n2-u4897f07-qwen36 against baseline-u4897f07-qwen36: per prompt 4.0631, pooled 4.0632 over 12 request pairs
- Q2: spec-mtpe-n3-u4897f07-qwen36 against baseline-u4897f07-qwen36: per prompt 5.2465, pooled 5.2465 over 12 request pairs
- Q2: spec-mtpe-n2-u4897f07-mtp1207 against baseline-u4897f07-mtp1207: per prompt 4.0665, pooled 4.0665 over 12 request pairs
- Q2: spec-mtpe-n3-u4897f07-mtp1207 against baseline-u4897f07-mtp1207: per prompt 5.2552, pooled 5.2552 over 12 request pairs
- the choice: spec-mtpe-n2-u4897f07-qwen36 against spec-mtpe-n3-u4897f07-qwen36: per prompt 0.7745, pooled 0.7745 over 12 request pairs
- the choice: spec-mtpe-n2-u4897f07-mtp1207 against spec-mtpe-n3-u4897f07-mtp1207: per prompt 0.7738, pooled 0.7738 over 12 request pairs
- Q3: spec-mtpe-n3-u4897f07-mtp1207 against spec-mtpe-n3-u4897f07-qwen36: per prompt 1.1007, pooled 1.1007 over 12 request pairs
- Q4: spec-mtpe-n3-u4897f07-mtp1207 over baseline-u4897f07-mtp1207 against spec-mtpe-n3-u4897f07-qwen36 over baseline-u4897f07-qwen36: per prompt 1.0017, pooled 1.0017 over 12 request pairs

### Over the first k tokens of both responses (k the fewer either generated)
- Q1: baseline-u4897f07-mtp1207 against baseline-u4897f07-qwen36: 1.0989 (1.0938 to 1.1041, 95.00 %), 2 prompts
- Q3: spec-mtpe-n3-u4897f07-mtp1207 against spec-mtpe-n3-u4897f07-qwen36: 1.1007 (1.0960 to 1.1055, 95.00 %), 2 prompts

### Each arm's requests
- baseline-u4897f07-qwen36: 12 counted requests; tokens median 64, 0 reached 2,048; prompt tokens median 15; median ms to the first streamed token 1.0, to the last reasoning chunk 1.2 (0 with none), to the first answer chunk 1.2 (0 with none), whole 1.3
  - ended with answer text: 0 of 12; by kind classification 0 of 6, creative_writing 0 of 6
- spec-mtpe-n2-u4897f07-qwen36: 12 counted requests; tokens median 64, 0 reached 2,048; prompt tokens median 15; median ms to the first streamed token 0.9, to the last reasoning chunk 1.1 (0 with none), to the first answer chunk 1.1 (0 with none), whole 1.5
  - ended with answer text: 0 of 12; by kind classification 0 of 6, creative_writing 0 of 6
  - drafted tokens accepted: 384 of 744 (0.5161)
- spec-mtpe-n3-u4897f07-qwen36: 12 counted requests; tokens median 64, 0 reached 2,048; prompt tokens median 15; median ms to the first streamed token 1.0, to the last reasoning chunk 1.2 (0 with none), to the first answer chunk 1.2 (0 with none), whole 1.5
  - ended with answer text: 0 of 12; by kind classification 0 of 6, creative_writing 0 of 6
  - drafted tokens accepted: 468 of 864 (0.5417)
- baseline-u4897f07-mtp1207: 12 counted requests; tokens median 64, 0 reached 2,048; prompt tokens median 15; median ms to the first streamed token 0.7, to the last reasoning chunk 0.8 (0 with none), to the first answer chunk 0.8 (0 with none), whole 1.0
  - ended with answer text: 0 of 12; by kind classification 0 of 6, creative_writing 0 of 6
- spec-mtpe-n2-u4897f07-mtp1207: 12 counted requests; tokens median 64, 0 reached 2,048; prompt tokens median 15; median ms to the first streamed token 1.1, to the last reasoning chunk 1.3 (0 with none), to the first answer chunk 1.3 (0 with none), whole 1.5
  - ended with answer text: 0 of 12; by kind classification 0 of 6, creative_writing 0 of 6
  - drafted tokens accepted: 384 of 744 (0.5161)
- spec-mtpe-n3-u4897f07-mtp1207: 12 counted requests; tokens median 64, 0 reached 2,048; prompt tokens median 15; median ms to the first streamed token 0.9, to the last reasoning chunk 1.0 (0 with none), to the first answer chunk 1.0 (0 with none), whole 1.5
  - ended with answer text: 0 of 12; by kind classification 0 of 6, creative_writing 0 of 6
  - drafted tokens accepted: 468 of 864 (0.5417)

### Acceptance by draft position (each request's own `acc per pos` line, the mean over requests)
- spec-mtpe-n2-u4897f07-qwen36: - over 0 requests, 12 not read
- spec-mtpe-n3-u4897f07-qwen36: - over 0 requests, 12 not read
- spec-mtpe-n2-u4897f07-mtp1207: - over 0 requests, 12 not read
- spec-mtpe-n3-u4897f07-mtp1207: - over 0 requests, 12 not read

### A step's tokens and cost (the first dated addendum; the log's step counts)
- spec-mtpe-n2-u4897f07-qwen36: 1.9688 tokens a verification step, a step costing 0.4922 times its model's time per token without speculation, over 12 requests; draft calls 384, of which with a draft 384
- spec-mtpe-n3-u4897f07-qwen36: 1.9688 tokens a verification step, a step costing 0.3812 times its model's time per token without speculation, over 12 requests; draft calls 384, of which with a draft 384
- spec-mtpe-n2-u4897f07-mtp1207: 1.9688 tokens a verification step, a step costing 0.4918 times its model's time per token without speculation, over 12 requests; draft calls 384, of which with a draft 384
- spec-mtpe-n3-u4897f07-mtp1207: 1.9688 tokens a verification step, a step costing 0.3806 times its model's time per token without speculation, over 12 requests; draft calls 384, of which with a draft 384

### Each depth's text against no speculation, within each model
- spec-mtpe-n2-u4897f07-qwen36: the same text as baseline-u4897f07-qwen36 in every block in 2 of 2 prompts
- spec-mtpe-n3-u4897f07-qwen36: the same text as baseline-u4897f07-qwen36 in every block in 2 of 2 prompts
- spec-mtpe-n2-u4897f07-mtp1207: the same text as baseline-u4897f07-mtp1207 in every block in 2 of 2 prompts
- spec-mtpe-n3-u4897f07-mtp1207: the same text as baseline-u4897f07-mtp1207 in every block in 2 of 2 prompts

### Every comparison by kind, and over the prompts whose every response ended
- Q1: baseline-u4897f07-mtp1207 against baseline-u4897f07-qwen36: classification 1.0989; creative_writing 1.0989; over the 0 prompts whose every response ended not estimable
- Q2: spec-mtpe-n2-u4897f07-qwen36 against baseline-u4897f07-qwen36: classification 4.0631; creative_writing 4.0631; over the 0 prompts whose every response ended not estimable
- Q2: spec-mtpe-n3-u4897f07-qwen36 against baseline-u4897f07-qwen36: classification 5.2465; creative_writing 5.2465; over the 0 prompts whose every response ended not estimable
- Q2: spec-mtpe-n2-u4897f07-mtp1207 against baseline-u4897f07-mtp1207: classification 4.0699; creative_writing 4.0632; over the 0 prompts whose every response ended not estimable
- Q2: spec-mtpe-n3-u4897f07-mtp1207 against baseline-u4897f07-mtp1207: classification 5.2552; creative_writing 5.2552; over the 0 prompts whose every response ended not estimable
- the choice: spec-mtpe-n2-u4897f07-qwen36 against spec-mtpe-n3-u4897f07-qwen36: classification 0.7745; creative_writing 0.7745; over the 0 prompts whose every response ended not estimable
- the choice: spec-mtpe-n2-u4897f07-mtp1207 against spec-mtpe-n3-u4897f07-mtp1207: classification 0.7745; creative_writing 0.7732; over the 0 prompts whose every response ended not estimable
- Q3: spec-mtpe-n3-u4897f07-mtp1207 against spec-mtpe-n3-u4897f07-qwen36: classification 1.1007; creative_writing 1.1007; over the 0 prompts whose every response ended not estimable
- Q4: spec-mtpe-n3-u4897f07-mtp1207 over baseline-u4897f07-mtp1207 against spec-mtpe-n3-u4897f07-qwen36 over baseline-u4897f07-qwen36: classification 1.0017; creative_writing 1.0017; over the 0 prompts whose every response ended not estimable

### Each Qwen4 arm against Phase I's arm of the same depth (a change of build and session together)
- not computed: Phase I's run is not the fixture's

### The grades (analysis/n_grade.py, RUN_DIR/n_grade.json)
- baseline-u4897f07-qwen36: GSM8K strict 12 and lenient 0 of 12, time per correct response 0.0 s and -; HumanEval passed 0 of 0, time per correct response -
  - the readings disagree: rep0 dolly10712_creative_writing: "c22 c23 c24 c25 c26 c27 c28 c29 c30 c31 c32 c33 c34 c35 c36 c37 c38 c39 c40 c41 c42 c43 c44 c45 c46 c47 c48 c49 c50 c51 c52 c53 c54 c55 c56 c57 c58 c59 c60 c61 c62 c63 c64 "
  - the readings disagree: rep0 dolly2148_classification: "c22 c23 c24 c25 c26 c27 c28 c29 c30 c31 c32 c33 c34 c35 c36 c37 c38 c39 c40 c41 c42 c43 c44 c45 c46 c47 c48 c49 c50 c51 c52 c53 c54 c55 c56 c57 c58 c59 c60 c61 c62 c63 c64 "
  - the readings disagree: rep1 dolly10712_creative_writing: "c22 c23 c24 c25 c26 c27 c28 c29 c30 c31 c32 c33 c34 c35 c36 c37 c38 c39 c40 c41 c42 c43 c44 c45 c46 c47 c48 c49 c50 c51 c52 c53 c54 c55 c56 c57 c58 c59 c60 c61 c62 c63 c64 "
  - the readings disagree: rep1 dolly2148_classification: "c22 c23 c24 c25 c26 c27 c28 c29 c30 c31 c32 c33 c34 c35 c36 c37 c38 c39 c40 c41 c42 c43 c44 c45 c46 c47 c48 c49 c50 c51 c52 c53 c54 c55 c56 c57 c58 c59 c60 c61 c62 c63 c64 "
  - the readings disagree: rep2 dolly10712_creative_writing: "c22 c23 c24 c25 c26 c27 c28 c29 c30 c31 c32 c33 c34 c35 c36 c37 c38 c39 c40 c41 c42 c43 c44 c45 c46 c47 c48 c49 c50 c51 c52 c53 c54 c55 c56 c57 c58 c59 c60 c61 c62 c63 c64 "
  - the readings disagree: rep2 dolly2148_classification: "c22 c23 c24 c25 c26 c27 c28 c29 c30 c31 c32 c33 c34 c35 c36 c37 c38 c39 c40 c41 c42 c43 c44 c45 c46 c47 c48 c49 c50 c51 c52 c53 c54 c55 c56 c57 c58 c59 c60 c61 c62 c63 c64 "
  - the readings disagree: rep3 dolly10712_creative_writing: "c22 c23 c24 c25 c26 c27 c28 c29 c30 c31 c32 c33 c34 c35 c36 c37 c38 c39 c40 c41 c42 c43 c44 c45 c46 c47 c48 c49 c50 c51 c52 c53 c54 c55 c56 c57 c58 c59 c60 c61 c62 c63 c64 "
  - the readings disagree: rep3 dolly2148_classification: "c22 c23 c24 c25 c26 c27 c28 c29 c30 c31 c32 c33 c34 c35 c36 c37 c38 c39 c40 c41 c42 c43 c44 c45 c46 c47 c48 c49 c50 c51 c52 c53 c54 c55 c56 c57 c58 c59 c60 c61 c62 c63 c64 "
  - the readings disagree: rep4 dolly10712_creative_writing: "c22 c23 c24 c25 c26 c27 c28 c29 c30 c31 c32 c33 c34 c35 c36 c37 c38 c39 c40 c41 c42 c43 c44 c45 c46 c47 c48 c49 c50 c51 c52 c53 c54 c55 c56 c57 c58 c59 c60 c61 c62 c63 c64 "
  - the readings disagree: rep4 dolly2148_classification: "c22 c23 c24 c25 c26 c27 c28 c29 c30 c31 c32 c33 c34 c35 c36 c37 c38 c39 c40 c41 c42 c43 c44 c45 c46 c47 c48 c49 c50 c51 c52 c53 c54 c55 c56 c57 c58 c59 c60 c61 c62 c63 c64 "
  - the readings disagree: rep5 dolly10712_creative_writing: "c22 c23 c24 c25 c26 c27 c28 c29 c30 c31 c32 c33 c34 c35 c36 c37 c38 c39 c40 c41 c42 c43 c44 c45 c46 c47 c48 c49 c50 c51 c52 c53 c54 c55 c56 c57 c58 c59 c60 c61 c62 c63 c64 "
  - the readings disagree: rep5 dolly2148_classification: "c22 c23 c24 c25 c26 c27 c28 c29 c30 c31 c32 c33 c34 c35 c36 c37 c38 c39 c40 c41 c42 c43 c44 c45 c46 c47 c48 c49 c50 c51 c52 c53 c54 c55 c56 c57 c58 c59 c60 c61 c62 c63 c64 "
- spec-mtpe-n2-u4897f07-qwen36: GSM8K strict 12 and lenient 0 of 12, time per correct response 0.0 s and -; HumanEval passed 0 of 0, time per correct response -
  - the readings disagree: rep0 dolly10712_creative_writing: "c22 c23 c24 c25 c26 c27 c28 c29 c30 c31 c32 c33 c34 c35 c36 c37 c38 c39 c40 c41 c42 c43 c44 c45 c46 c47 c48 c49 c50 c51 c52 c53 c54 c55 c56 c57 c58 c59 c60 c61 c62 c63 c64 "
  - the readings disagree: rep0 dolly2148_classification: "c22 c23 c24 c25 c26 c27 c28 c29 c30 c31 c32 c33 c34 c35 c36 c37 c38 c39 c40 c41 c42 c43 c44 c45 c46 c47 c48 c49 c50 c51 c52 c53 c54 c55 c56 c57 c58 c59 c60 c61 c62 c63 c64 "
  - the readings disagree: rep1 dolly10712_creative_writing: "c22 c23 c24 c25 c26 c27 c28 c29 c30 c31 c32 c33 c34 c35 c36 c37 c38 c39 c40 c41 c42 c43 c44 c45 c46 c47 c48 c49 c50 c51 c52 c53 c54 c55 c56 c57 c58 c59 c60 c61 c62 c63 c64 "
  - the readings disagree: rep1 dolly2148_classification: "c22 c23 c24 c25 c26 c27 c28 c29 c30 c31 c32 c33 c34 c35 c36 c37 c38 c39 c40 c41 c42 c43 c44 c45 c46 c47 c48 c49 c50 c51 c52 c53 c54 c55 c56 c57 c58 c59 c60 c61 c62 c63 c64 "
  - the readings disagree: rep2 dolly10712_creative_writing: "c22 c23 c24 c25 c26 c27 c28 c29 c30 c31 c32 c33 c34 c35 c36 c37 c38 c39 c40 c41 c42 c43 c44 c45 c46 c47 c48 c49 c50 c51 c52 c53 c54 c55 c56 c57 c58 c59 c60 c61 c62 c63 c64 "
  - the readings disagree: rep2 dolly2148_classification: "c22 c23 c24 c25 c26 c27 c28 c29 c30 c31 c32 c33 c34 c35 c36 c37 c38 c39 c40 c41 c42 c43 c44 c45 c46 c47 c48 c49 c50 c51 c52 c53 c54 c55 c56 c57 c58 c59 c60 c61 c62 c63 c64 "
  - the readings disagree: rep3 dolly10712_creative_writing: "c22 c23 c24 c25 c26 c27 c28 c29 c30 c31 c32 c33 c34 c35 c36 c37 c38 c39 c40 c41 c42 c43 c44 c45 c46 c47 c48 c49 c50 c51 c52 c53 c54 c55 c56 c57 c58 c59 c60 c61 c62 c63 c64 "
  - the readings disagree: rep3 dolly2148_classification: "c22 c23 c24 c25 c26 c27 c28 c29 c30 c31 c32 c33 c34 c35 c36 c37 c38 c39 c40 c41 c42 c43 c44 c45 c46 c47 c48 c49 c50 c51 c52 c53 c54 c55 c56 c57 c58 c59 c60 c61 c62 c63 c64 "
  - the readings disagree: rep4 dolly10712_creative_writing: "c22 c23 c24 c25 c26 c27 c28 c29 c30 c31 c32 c33 c34 c35 c36 c37 c38 c39 c40 c41 c42 c43 c44 c45 c46 c47 c48 c49 c50 c51 c52 c53 c54 c55 c56 c57 c58 c59 c60 c61 c62 c63 c64 "
  - the readings disagree: rep4 dolly2148_classification: "c22 c23 c24 c25 c26 c27 c28 c29 c30 c31 c32 c33 c34 c35 c36 c37 c38 c39 c40 c41 c42 c43 c44 c45 c46 c47 c48 c49 c50 c51 c52 c53 c54 c55 c56 c57 c58 c59 c60 c61 c62 c63 c64 "
  - the readings disagree: rep5 dolly10712_creative_writing: "c22 c23 c24 c25 c26 c27 c28 c29 c30 c31 c32 c33 c34 c35 c36 c37 c38 c39 c40 c41 c42 c43 c44 c45 c46 c47 c48 c49 c50 c51 c52 c53 c54 c55 c56 c57 c58 c59 c60 c61 c62 c63 c64 "
  - the readings disagree: rep5 dolly2148_classification: "c22 c23 c24 c25 c26 c27 c28 c29 c30 c31 c32 c33 c34 c35 c36 c37 c38 c39 c40 c41 c42 c43 c44 c45 c46 c47 c48 c49 c50 c51 c52 c53 c54 c55 c56 c57 c58 c59 c60 c61 c62 c63 c64 "
- spec-mtpe-n3-u4897f07-qwen36: GSM8K strict 12 and lenient 0 of 12, time per correct response 0.0 s and -; HumanEval passed 0 of 0, time per correct response -
  - the readings disagree: rep0 dolly10712_creative_writing: "c22 c23 c24 c25 c26 c27 c28 c29 c30 c31 c32 c33 c34 c35 c36 c37 c38 c39 c40 c41 c42 c43 c44 c45 c46 c47 c48 c49 c50 c51 c52 c53 c54 c55 c56 c57 c58 c59 c60 c61 c62 c63 c64 "
  - the readings disagree: rep0 dolly2148_classification: "c22 c23 c24 c25 c26 c27 c28 c29 c30 c31 c32 c33 c34 c35 c36 c37 c38 c39 c40 c41 c42 c43 c44 c45 c46 c47 c48 c49 c50 c51 c52 c53 c54 c55 c56 c57 c58 c59 c60 c61 c62 c63 c64 "
  - the readings disagree: rep1 dolly10712_creative_writing: "c22 c23 c24 c25 c26 c27 c28 c29 c30 c31 c32 c33 c34 c35 c36 c37 c38 c39 c40 c41 c42 c43 c44 c45 c46 c47 c48 c49 c50 c51 c52 c53 c54 c55 c56 c57 c58 c59 c60 c61 c62 c63 c64 "
  - the readings disagree: rep1 dolly2148_classification: "c22 c23 c24 c25 c26 c27 c28 c29 c30 c31 c32 c33 c34 c35 c36 c37 c38 c39 c40 c41 c42 c43 c44 c45 c46 c47 c48 c49 c50 c51 c52 c53 c54 c55 c56 c57 c58 c59 c60 c61 c62 c63 c64 "
  - the readings disagree: rep2 dolly10712_creative_writing: "c22 c23 c24 c25 c26 c27 c28 c29 c30 c31 c32 c33 c34 c35 c36 c37 c38 c39 c40 c41 c42 c43 c44 c45 c46 c47 c48 c49 c50 c51 c52 c53 c54 c55 c56 c57 c58 c59 c60 c61 c62 c63 c64 "
  - the readings disagree: rep2 dolly2148_classification: "c22 c23 c24 c25 c26 c27 c28 c29 c30 c31 c32 c33 c34 c35 c36 c37 c38 c39 c40 c41 c42 c43 c44 c45 c46 c47 c48 c49 c50 c51 c52 c53 c54 c55 c56 c57 c58 c59 c60 c61 c62 c63 c64 "
  - the readings disagree: rep3 dolly10712_creative_writing: "c22 c23 c24 c25 c26 c27 c28 c29 c30 c31 c32 c33 c34 c35 c36 c37 c38 c39 c40 c41 c42 c43 c44 c45 c46 c47 c48 c49 c50 c51 c52 c53 c54 c55 c56 c57 c58 c59 c60 c61 c62 c63 c64 "
  - the readings disagree: rep3 dolly2148_classification: "c22 c23 c24 c25 c26 c27 c28 c29 c30 c31 c32 c33 c34 c35 c36 c37 c38 c39 c40 c41 c42 c43 c44 c45 c46 c47 c48 c49 c50 c51 c52 c53 c54 c55 c56 c57 c58 c59 c60 c61 c62 c63 c64 "
  - the readings disagree: rep4 dolly10712_creative_writing: "c22 c23 c24 c25 c26 c27 c28 c29 c30 c31 c32 c33 c34 c35 c36 c37 c38 c39 c40 c41 c42 c43 c44 c45 c46 c47 c48 c49 c50 c51 c52 c53 c54 c55 c56 c57 c58 c59 c60 c61 c62 c63 c64 "
  - the readings disagree: rep4 dolly2148_classification: "c22 c23 c24 c25 c26 c27 c28 c29 c30 c31 c32 c33 c34 c35 c36 c37 c38 c39 c40 c41 c42 c43 c44 c45 c46 c47 c48 c49 c50 c51 c52 c53 c54 c55 c56 c57 c58 c59 c60 c61 c62 c63 c64 "
  - the readings disagree: rep5 dolly10712_creative_writing: "c22 c23 c24 c25 c26 c27 c28 c29 c30 c31 c32 c33 c34 c35 c36 c37 c38 c39 c40 c41 c42 c43 c44 c45 c46 c47 c48 c49 c50 c51 c52 c53 c54 c55 c56 c57 c58 c59 c60 c61 c62 c63 c64 "
  - the readings disagree: rep5 dolly2148_classification: "c22 c23 c24 c25 c26 c27 c28 c29 c30 c31 c32 c33 c34 c35 c36 c37 c38 c39 c40 c41 c42 c43 c44 c45 c46 c47 c48 c49 c50 c51 c52 c53 c54 c55 c56 c57 c58 c59 c60 c61 c62 c63 c64 "
- baseline-u4897f07-mtp1207: GSM8K strict 12 and lenient 0 of 12, time per correct response 0.0 s and -; HumanEval passed 0 of 0, time per correct response -
  - the readings disagree: rep0 dolly10712_creative_writing: "c22 c23 c24 c25 c26 c27 c28 c29 c30 c31 c32 c33 c34 c35 c36 c37 c38 c39 c40 c41 c42 c43 c44 c45 c46 c47 c48 c49 c50 c51 c52 c53 c54 c55 c56 c57 c58 c59 c60 c61 c62 c63 c64 "
  - the readings disagree: rep0 dolly2148_classification: "c22 c23 c24 c25 c26 c27 c28 c29 c30 c31 c32 c33 c34 c35 c36 c37 c38 c39 c40 c41 c42 c43 c44 c45 c46 c47 c48 c49 c50 c51 c52 c53 c54 c55 c56 c57 c58 c59 c60 c61 c62 c63 c64 "
  - the readings disagree: rep1 dolly10712_creative_writing: "c22 c23 c24 c25 c26 c27 c28 c29 c30 c31 c32 c33 c34 c35 c36 c37 c38 c39 c40 c41 c42 c43 c44 c45 c46 c47 c48 c49 c50 c51 c52 c53 c54 c55 c56 c57 c58 c59 c60 c61 c62 c63 c64 "
  - the readings disagree: rep1 dolly2148_classification: "c22 c23 c24 c25 c26 c27 c28 c29 c30 c31 c32 c33 c34 c35 c36 c37 c38 c39 c40 c41 c42 c43 c44 c45 c46 c47 c48 c49 c50 c51 c52 c53 c54 c55 c56 c57 c58 c59 c60 c61 c62 c63 c64 "
  - the readings disagree: rep2 dolly10712_creative_writing: "c22 c23 c24 c25 c26 c27 c28 c29 c30 c31 c32 c33 c34 c35 c36 c37 c38 c39 c40 c41 c42 c43 c44 c45 c46 c47 c48 c49 c50 c51 c52 c53 c54 c55 c56 c57 c58 c59 c60 c61 c62 c63 c64 "
  - the readings disagree: rep2 dolly2148_classification: "c22 c23 c24 c25 c26 c27 c28 c29 c30 c31 c32 c33 c34 c35 c36 c37 c38 c39 c40 c41 c42 c43 c44 c45 c46 c47 c48 c49 c50 c51 c52 c53 c54 c55 c56 c57 c58 c59 c60 c61 c62 c63 c64 "
  - the readings disagree: rep3 dolly10712_creative_writing: "c22 c23 c24 c25 c26 c27 c28 c29 c30 c31 c32 c33 c34 c35 c36 c37 c38 c39 c40 c41 c42 c43 c44 c45 c46 c47 c48 c49 c50 c51 c52 c53 c54 c55 c56 c57 c58 c59 c60 c61 c62 c63 c64 "
  - the readings disagree: rep3 dolly2148_classification: "c22 c23 c24 c25 c26 c27 c28 c29 c30 c31 c32 c33 c34 c35 c36 c37 c38 c39 c40 c41 c42 c43 c44 c45 c46 c47 c48 c49 c50 c51 c52 c53 c54 c55 c56 c57 c58 c59 c60 c61 c62 c63 c64 "
  - the readings disagree: rep4 dolly10712_creative_writing: "c22 c23 c24 c25 c26 c27 c28 c29 c30 c31 c32 c33 c34 c35 c36 c37 c38 c39 c40 c41 c42 c43 c44 c45 c46 c47 c48 c49 c50 c51 c52 c53 c54 c55 c56 c57 c58 c59 c60 c61 c62 c63 c64 "
  - the readings disagree: rep4 dolly2148_classification: "c22 c23 c24 c25 c26 c27 c28 c29 c30 c31 c32 c33 c34 c35 c36 c37 c38 c39 c40 c41 c42 c43 c44 c45 c46 c47 c48 c49 c50 c51 c52 c53 c54 c55 c56 c57 c58 c59 c60 c61 c62 c63 c64 "
  - the readings disagree: rep5 dolly10712_creative_writing: "c22 c23 c24 c25 c26 c27 c28 c29 c30 c31 c32 c33 c34 c35 c36 c37 c38 c39 c40 c41 c42 c43 c44 c45 c46 c47 c48 c49 c50 c51 c52 c53 c54 c55 c56 c57 c58 c59 c60 c61 c62 c63 c64 "
  - the readings disagree: rep5 dolly2148_classification: "c22 c23 c24 c25 c26 c27 c28 c29 c30 c31 c32 c33 c34 c35 c36 c37 c38 c39 c40 c41 c42 c43 c44 c45 c46 c47 c48 c49 c50 c51 c52 c53 c54 c55 c56 c57 c58 c59 c60 c61 c62 c63 c64 "
- spec-mtpe-n2-u4897f07-mtp1207: GSM8K strict 12 and lenient 0 of 12, time per correct response 0.0 s and -; HumanEval passed 0 of 0, time per correct response -
  - the readings disagree: rep0 dolly10712_creative_writing: "c22 c23 c24 c25 c26 c27 c28 c29 c30 c31 c32 c33 c34 c35 c36 c37 c38 c39 c40 c41 c42 c43 c44 c45 c46 c47 c48 c49 c50 c51 c52 c53 c54 c55 c56 c57 c58 c59 c60 c61 c62 c63 c64 "
  - the readings disagree: rep0 dolly2148_classification: "c22 c23 c24 c25 c26 c27 c28 c29 c30 c31 c32 c33 c34 c35 c36 c37 c38 c39 c40 c41 c42 c43 c44 c45 c46 c47 c48 c49 c50 c51 c52 c53 c54 c55 c56 c57 c58 c59 c60 c61 c62 c63 c64 "
  - the readings disagree: rep1 dolly10712_creative_writing: "c22 c23 c24 c25 c26 c27 c28 c29 c30 c31 c32 c33 c34 c35 c36 c37 c38 c39 c40 c41 c42 c43 c44 c45 c46 c47 c48 c49 c50 c51 c52 c53 c54 c55 c56 c57 c58 c59 c60 c61 c62 c63 c64 "
  - the readings disagree: rep1 dolly2148_classification: "c22 c23 c24 c25 c26 c27 c28 c29 c30 c31 c32 c33 c34 c35 c36 c37 c38 c39 c40 c41 c42 c43 c44 c45 c46 c47 c48 c49 c50 c51 c52 c53 c54 c55 c56 c57 c58 c59 c60 c61 c62 c63 c64 "
  - the readings disagree: rep2 dolly10712_creative_writing: "c22 c23 c24 c25 c26 c27 c28 c29 c30 c31 c32 c33 c34 c35 c36 c37 c38 c39 c40 c41 c42 c43 c44 c45 c46 c47 c48 c49 c50 c51 c52 c53 c54 c55 c56 c57 c58 c59 c60 c61 c62 c63 c64 "
  - the readings disagree: rep2 dolly2148_classification: "c22 c23 c24 c25 c26 c27 c28 c29 c30 c31 c32 c33 c34 c35 c36 c37 c38 c39 c40 c41 c42 c43 c44 c45 c46 c47 c48 c49 c50 c51 c52 c53 c54 c55 c56 c57 c58 c59 c60 c61 c62 c63 c64 "
  - the readings disagree: rep3 dolly10712_creative_writing: "c22 c23 c24 c25 c26 c27 c28 c29 c30 c31 c32 c33 c34 c35 c36 c37 c38 c39 c40 c41 c42 c43 c44 c45 c46 c47 c48 c49 c50 c51 c52 c53 c54 c55 c56 c57 c58 c59 c60 c61 c62 c63 c64 "
  - the readings disagree: rep3 dolly2148_classification: "c22 c23 c24 c25 c26 c27 c28 c29 c30 c31 c32 c33 c34 c35 c36 c37 c38 c39 c40 c41 c42 c43 c44 c45 c46 c47 c48 c49 c50 c51 c52 c53 c54 c55 c56 c57 c58 c59 c60 c61 c62 c63 c64 "
  - the readings disagree: rep4 dolly10712_creative_writing: "c22 c23 c24 c25 c26 c27 c28 c29 c30 c31 c32 c33 c34 c35 c36 c37 c38 c39 c40 c41 c42 c43 c44 c45 c46 c47 c48 c49 c50 c51 c52 c53 c54 c55 c56 c57 c58 c59 c60 c61 c62 c63 c64 "
  - the readings disagree: rep4 dolly2148_classification: "c22 c23 c24 c25 c26 c27 c28 c29 c30 c31 c32 c33 c34 c35 c36 c37 c38 c39 c40 c41 c42 c43 c44 c45 c46 c47 c48 c49 c50 c51 c52 c53 c54 c55 c56 c57 c58 c59 c60 c61 c62 c63 c64 "
  - the readings disagree: rep5 dolly10712_creative_writing: "c22 c23 c24 c25 c26 c27 c28 c29 c30 c31 c32 c33 c34 c35 c36 c37 c38 c39 c40 c41 c42 c43 c44 c45 c46 c47 c48 c49 c50 c51 c52 c53 c54 c55 c56 c57 c58 c59 c60 c61 c62 c63 c64 "
  - the readings disagree: rep5 dolly2148_classification: "c22 c23 c24 c25 c26 c27 c28 c29 c30 c31 c32 c33 c34 c35 c36 c37 c38 c39 c40 c41 c42 c43 c44 c45 c46 c47 c48 c49 c50 c51 c52 c53 c54 c55 c56 c57 c58 c59 c60 c61 c62 c63 c64 "
- spec-mtpe-n3-u4897f07-mtp1207: GSM8K strict 12 and lenient 0 of 12, time per correct response 0.0 s and -; HumanEval passed 0 of 0, time per correct response -
  - the readings disagree: rep0 dolly10712_creative_writing: "c22 c23 c24 c25 c26 c27 c28 c29 c30 c31 c32 c33 c34 c35 c36 c37 c38 c39 c40 c41 c42 c43 c44 c45 c46 c47 c48 c49 c50 c51 c52 c53 c54 c55 c56 c57 c58 c59 c60 c61 c62 c63 c64 "
  - the readings disagree: rep0 dolly2148_classification: "c22 c23 c24 c25 c26 c27 c28 c29 c30 c31 c32 c33 c34 c35 c36 c37 c38 c39 c40 c41 c42 c43 c44 c45 c46 c47 c48 c49 c50 c51 c52 c53 c54 c55 c56 c57 c58 c59 c60 c61 c62 c63 c64 "
  - the readings disagree: rep1 dolly10712_creative_writing: "c22 c23 c24 c25 c26 c27 c28 c29 c30 c31 c32 c33 c34 c35 c36 c37 c38 c39 c40 c41 c42 c43 c44 c45 c46 c47 c48 c49 c50 c51 c52 c53 c54 c55 c56 c57 c58 c59 c60 c61 c62 c63 c64 "
  - the readings disagree: rep1 dolly2148_classification: "c22 c23 c24 c25 c26 c27 c28 c29 c30 c31 c32 c33 c34 c35 c36 c37 c38 c39 c40 c41 c42 c43 c44 c45 c46 c47 c48 c49 c50 c51 c52 c53 c54 c55 c56 c57 c58 c59 c60 c61 c62 c63 c64 "
  - the readings disagree: rep2 dolly10712_creative_writing: "c22 c23 c24 c25 c26 c27 c28 c29 c30 c31 c32 c33 c34 c35 c36 c37 c38 c39 c40 c41 c42 c43 c44 c45 c46 c47 c48 c49 c50 c51 c52 c53 c54 c55 c56 c57 c58 c59 c60 c61 c62 c63 c64 "
  - the readings disagree: rep2 dolly2148_classification: "c22 c23 c24 c25 c26 c27 c28 c29 c30 c31 c32 c33 c34 c35 c36 c37 c38 c39 c40 c41 c42 c43 c44 c45 c46 c47 c48 c49 c50 c51 c52 c53 c54 c55 c56 c57 c58 c59 c60 c61 c62 c63 c64 "
  - the readings disagree: rep3 dolly10712_creative_writing: "c22 c23 c24 c25 c26 c27 c28 c29 c30 c31 c32 c33 c34 c35 c36 c37 c38 c39 c40 c41 c42 c43 c44 c45 c46 c47 c48 c49 c50 c51 c52 c53 c54 c55 c56 c57 c58 c59 c60 c61 c62 c63 c64 "
  - the readings disagree: rep3 dolly2148_classification: "c22 c23 c24 c25 c26 c27 c28 c29 c30 c31 c32 c33 c34 c35 c36 c37 c38 c39 c40 c41 c42 c43 c44 c45 c46 c47 c48 c49 c50 c51 c52 c53 c54 c55 c56 c57 c58 c59 c60 c61 c62 c63 c64 "
  - the readings disagree: rep4 dolly10712_creative_writing: "c22 c23 c24 c25 c26 c27 c28 c29 c30 c31 c32 c33 c34 c35 c36 c37 c38 c39 c40 c41 c42 c43 c44 c45 c46 c47 c48 c49 c50 c51 c52 c53 c54 c55 c56 c57 c58 c59 c60 c61 c62 c63 c64 "
  - the readings disagree: rep4 dolly2148_classification: "c22 c23 c24 c25 c26 c27 c28 c29 c30 c31 c32 c33 c34 c35 c36 c37 c38 c39 c40 c41 c42 c43 c44 c45 c46 c47 c48 c49 c50 c51 c52 c53 c54 c55 c56 c57 c58 c59 c60 c61 c62 c63 c64 "
  - the readings disagree: rep5 dolly10712_creative_writing: "c22 c23 c24 c25 c26 c27 c28 c29 c30 c31 c32 c33 c34 c35 c36 c37 c38 c39 c40 c41 c42 c43 c44 c45 c46 c47 c48 c49 c50 c51 c52 c53 c54 c55 c56 c57 c58 c59 c60 c61 c62 c63 c64 "
  - the readings disagree: rep5 dolly2148_classification: "c22 c23 c24 c25 c26 c27 c28 c29 c30 c31 c32 c33 c34 c35 c36 c37 c38 c39 c40 c41 c42 c43 c44 c45 c46 c47 c48 c49 c50 c51 c52 c53 c54 c55 c56 c57 c58 c59 c60 c61 c62 c63 c64 "
- counted requests graded: 72; graded responses read: 72

### The files' bits per weight (docs/weights/n_files.json)
- Qwen3.6: MTP layer 4.02; attention and linear attention 8.59; embeddings and output 7.53; norms 32.00; routed experts 3.78; router 32.00; shared expert 8.52
- Qwen4: MTP layer 5.53; attention and linear attention 6.85; embeddings and output 6.03; hyper-connections 7.55; norms 32.00; per-layer embeddings 4.51; routed experts 4.33; router 32.00; shared expert 8.52

### Clocks, power and memory in decode windows
- telemetry.csv is missing or unreadable
