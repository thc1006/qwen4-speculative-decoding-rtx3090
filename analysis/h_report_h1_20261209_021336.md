# Phase H, h1_20261209_021336: 3600 of 3600 requests counted

## Requests
- requests with no counted attempt after both retry rounds: 0
- prompts left out for a counted request with fewer than 32 tokens or an end other than length or stop: none

## Crashes

By arm and class (as counted):

### The crash rule (D and O crashes, weighted by the prompt tokens sent, each MTP arm against its own build's baseline)
- spec-mtpe-n1 against baseline: 0 own crashes against the baseline's 0; tokens 82,008 against 82,008 (share 0.5000); p 1.0000: not failing
- spec-mtpe-n2 against baseline: 0 own crashes against the baseline's 0; tokens 82,008 against 82,008 (share 0.5000); p 1.0000: not failing
- spec-mtpe-n1-pr33778 against baseline-pr33778: 0 own crashes against the baseline's 0; tokens 82,008 against 82,008 (share 0.5000); p 1.0000: not failing
- spec-mtpe-n2-pr33778 against baseline-pr33778: 0 own crashes against the baseline's 0; tokens 82,008 against 82,008 (share 0.5000); p 1.0000: not failing

Every Xid line in kernel.log: 0

## The families
| family | comparison | prompts | blocks | ratio | interval | df | verdict |
|---|---|---|---|---|---|---|---|
| known negative | baseline-pr33778 against baseline | 100 | 6 | 0.9996 | 0.9988 to 1.0003 (90.00 %) | 5.0 | within 0.99 to 1.01 |
| positive | spec-mtpe-n1 | 100 | 6 | 1.3073 | 1.2906 to 1.3242 (98.75 %) | 102.9 | faster |
| positive | spec-mtpe-n2 | 100 | 6 | 1.3698 | 1.3332 to 1.4074 (98.75 %) | 99.5 | faster |
| positive | spec-mtpe-n1-pr33778 | 100 | 6 | 1.3028 | 1.2854 to 1.3205 (98.75 %) | 100.1 | faster |
| positive | spec-mtpe-n2-pr33778 | 100 | 6 | 1.3857 | 1.3477 to 1.4248 (98.75 %) | 101.4 | faster |
| effect | depth 1 | 100 | 6 | 0.9966 | 0.9927 to 1.0005 (97.50 %) | 34.1 | not shown either way |
| effect | depth 2 | 100 | 6 | 1.0116 | 1.0063 to 1.0169 (97.50 %) | 57.5 | faster |
| tokens | spec-mtpe-n1-pr33778 against spec-mtpe-n1 | 100 | 6 | 0.9949 | 0.9921 to 0.9976 (97.50 %) | 99.0 | lower |
| tokens | spec-mtpe-n2-pr33778 against spec-mtpe-n2 | 100 | 6 | 1.0117 | 1.0068 to 1.0167 (97.50 %) | 99.0 | higher |
| choice | spec-mtpe-n1 against spec-mtpe-n2 | 100 | 6 | 0.9543 | 0.9421 to 0.9667 (95.00 %) | 100.3 | depth 1 more than 2 % slower |
| choice | spec-mtpe-n1-pr33778 against spec-mtpe-n2-pr33778 | 100 | 6 | 0.9402 | 0.9281 to 0.9524 (95.00 %) | 103.8 | depth 1 more than 2 % slower |

## Decision
- Phase A's rule on the stock build: depth 2
- Phase A's rule on the pr33778 build: depth 2
- later phases: the pr33778 build, depth 2; the setting applies to one request at a time, with thinking on, on prompts below 65,536 tokens
- the README says: Requests of 65,536 tokens or more keep Phase G's depth 1, and phases with thinking off or requests in flight keep depth 1, as Phase E decided; those depths were chosen on the stock build, and run here on the #33778 build.
- measured with the card at stock clocks (both offsets at 0)

## Predictions
- 1. the known negative holds: the two baselines' 90 % interval within 0.99 to 1.01: hit (0.9996, 0.9988 to 1.0003)
- 2. every MTP arm faster than its own build's baseline: hit
- 3. ratios to their own build's baseline, rounded to two decimals, in spec-mtpe-n1 1.23 to 1.40, spec-mtpe-n2 1.21 to 1.51, spec-mtpe-n1-pr33778 1.23 to 1.40, spec-mtpe-n2-pr33778 1.22 to 1.55: hit (spec-mtpe-n1 1.31, spec-mtpe-n2 1.37, spec-mtpe-n1-pr33778 1.30, spec-mtpe-n2-pr33778 1.39)
- 4. #33778 at depth 1: tokens a step and the #33778 effect round to 0.99 to 1.01: hit (0.99, 1.00)
- 5. #33778 at depth 2: tokens a step and the #33778 effect round to 1.01 to 1.02: hit (1.01, 1.01)
- 6. on each build depth 1 shown more than 2 % slower than depth 2 (the choice alone): hit

## Described, not judged
- spec-mtpe-n1: acceptance by draft position position 1 0.824 over 600 requests; tokens a step 1.824, step cost (tokens a step over the rate ratio) 1.396
- spec-mtpe-n2: acceptance by draft position position 1 0.816, position 2 0.434 over 600 requests; tokens a step 2.251, step cost (tokens a step over the rate ratio) 1.643
- spec-mtpe-n1-pr33778: acceptance by draft position position 1 0.815 over 600 requests; tokens a step 1.815, step cost (tokens a step over the rate ratio) 1.393
- spec-mtpe-n2-pr33778: acceptance by draft position position 1 0.804, position 2 0.473 over 600 requests; tokens a step 2.278, step cost (tokens a step over the rate ratio) 1.644
- decode rate, spec-mtpe-n1-pr33778 against spec-mtpe-n1 (no baselines): 0.9961 (0.9927 to 0.9996, 97.50 %)
- decode rate, spec-mtpe-n2-pr33778 against spec-mtpe-n2 (no baselines): 1.0112 (1.0060 to 1.0163, 97.50 %)
- baseline-pr33778 against baseline: identical text in 600 of 600 request pairs; median first differing character -; length ratio 1.000
- spec-mtpe-n1-pr33778 against spec-mtpe-n1: identical text in 600 of 600 request pairs; median first differing character -; length ratio 1.000
- spec-mtpe-n2-pr33778 against spec-mtpe-n2: identical text in 600 of 600 request pairs; median first differing character -; length ratio 1.000
- spec-mtpe-n1 against baseline: identical text in 18 of 600 request pairs; median first differing character 156.0; length ratio 1.063
- spec-mtpe-n2 against baseline: identical text in 36 of 600 request pairs; median first differing character 156.0; length ratio 1.039
- spec-mtpe-n1-pr33778 against baseline-pr33778: identical text in 18 of 600 request pairs; median first differing character 156.0; length ratio 1.063
- spec-mtpe-n2-pr33778 against baseline-pr33778: identical text in 36 of 600 request pairs; median first differing character 156.0; length ratio 1.039
- every comparison by kind (the mean of its per-request values over the kind's prompts):
  - brainstorming: known negative baseline-pr33778 against baseline 0.9995; positive spec-mtpe-n1 1.2474; positive spec-mtpe-n2 1.2293; positive spec-mtpe-n1-pr33778 1.2365; positive spec-mtpe-n2-pr33778 1.2345; effect depth 1 0.9912; effect depth 2 1.0043; tokens spec-mtpe-n1-pr33778 against spec-mtpe-n1 0.9894; tokens spec-mtpe-n2-pr33778 against spec-mtpe-n2 1.0026; choice spec-mtpe-n1 against spec-mtpe-n2 1.0148; choice spec-mtpe-n1-pr33778 against spec-mtpe-n2-pr33778 1.0016
  - classification: known negative baseline-pr33778 against baseline 1.0006; positive spec-mtpe-n1 1.2942; positive spec-mtpe-n2 1.3287; positive spec-mtpe-n1-pr33778 1.2888; positive spec-mtpe-n2-pr33778 1.3450; effect depth 1 0.9958; effect depth 2 1.0122; tokens spec-mtpe-n1-pr33778 against spec-mtpe-n1 0.9951; tokens spec-mtpe-n2-pr33778 against spec-mtpe-n2 1.0141; choice spec-mtpe-n1 against spec-mtpe-n2 0.9740; choice spec-mtpe-n1-pr33778 against spec-mtpe-n2-pr33778 0.9582
  - closed_qa: known negative baseline-pr33778 against baseline 0.9987; positive spec-mtpe-n1 1.3316; positive spec-mtpe-n2 1.4703; positive spec-mtpe-n1-pr33778 1.3364; positive spec-mtpe-n2-pr33778 1.4747; effect depth 1 1.0036; effect depth 2 1.0029; tokens spec-mtpe-n1-pr33778 against spec-mtpe-n1 0.9997; tokens spec-mtpe-n2-pr33778 against spec-mtpe-n2 1.0042; choice spec-mtpe-n1 against spec-mtpe-n2 0.9056; choice spec-mtpe-n1-pr33778 against spec-mtpe-n2-pr33778 0.9063
  - code: known negative baseline-pr33778 against baseline 0.9995; positive spec-mtpe-n1 1.3914; positive spec-mtpe-n2 1.5683; positive spec-mtpe-n1-pr33778 1.3900; positive spec-mtpe-n2-pr33778 1.5885; effect depth 1 0.9990; effect depth 2 1.0129; tokens spec-mtpe-n1-pr33778 against spec-mtpe-n1 0.9965; tokens spec-mtpe-n2-pr33778 against spec-mtpe-n2 1.0141; choice spec-mtpe-n1 against spec-mtpe-n2 0.8872; choice spec-mtpe-n1-pr33778 against spec-mtpe-n2-pr33778 0.8750
  - creative_writing: known negative baseline-pr33778 against baseline 0.9996; positive spec-mtpe-n1 1.2319; positive spec-mtpe-n2 1.2150; positive spec-mtpe-n1-pr33778 1.2253; positive spec-mtpe-n2-pr33778 1.2299; effect depth 1 0.9946; effect depth 2 1.0123; tokens spec-mtpe-n1-pr33778 against spec-mtpe-n1 0.9924; tokens spec-mtpe-n2-pr33778 against spec-mtpe-n2 1.0119; choice spec-mtpe-n1 against spec-mtpe-n2 1.0140; choice spec-mtpe-n1-pr33778 against spec-mtpe-n2-pr33778 0.9962
  - general_qa: known negative baseline-pr33778 against baseline 0.9986; positive spec-mtpe-n1 1.2418; positive spec-mtpe-n2 1.2351; positive spec-mtpe-n1-pr33778 1.2353; positive spec-mtpe-n2-pr33778 1.2482; effect depth 1 0.9948; effect depth 2 1.0106; tokens spec-mtpe-n1-pr33778 against spec-mtpe-n1 0.9918; tokens spec-mtpe-n2-pr33778 against spec-mtpe-n2 1.0091; choice spec-mtpe-n1 against spec-mtpe-n2 1.0054; choice spec-mtpe-n1-pr33778 against spec-mtpe-n2-pr33778 0.9897
  - information_extraction: known negative baseline-pr33778 against baseline 0.9994; positive spec-mtpe-n1 1.3259; positive spec-mtpe-n2 1.4282; positive spec-mtpe-n1-pr33778 1.3313; positive spec-mtpe-n2-pr33778 1.4632; effect depth 1 1.0041; effect depth 2 1.0245; tokens spec-mtpe-n1-pr33778 against spec-mtpe-n1 1.0018; tokens spec-mtpe-n2-pr33778 against spec-mtpe-n2 1.0246; choice spec-mtpe-n1 against spec-mtpe-n2 0.9283; choice spec-mtpe-n1-pr33778 against spec-mtpe-n2-pr33778 0.9099
  - math: known negative baseline-pr33778 against baseline 0.9993; positive spec-mtpe-n1 1.3862; positive spec-mtpe-n2 1.5357; positive spec-mtpe-n1-pr33778 1.3886; positive spec-mtpe-n2-pr33778 1.5670; effect depth 1 1.0018; effect depth 2 1.0204; tokens spec-mtpe-n1-pr33778 against spec-mtpe-n1 0.9994; tokens spec-mtpe-n2-pr33778 against spec-mtpe-n2 1.0218; choice spec-mtpe-n1 against spec-mtpe-n2 0.9026; choice spec-mtpe-n1-pr33778 against spec-mtpe-n2-pr33778 0.8862
  - open_qa: known negative baseline-pr33778 against baseline 1.0009; positive spec-mtpe-n1 1.3022; positive spec-mtpe-n2 1.3157; positive spec-mtpe-n1-pr33778 1.2828; positive spec-mtpe-n2-pr33778 1.3288; effect depth 1 0.9851; effect depth 2 1.0099; tokens spec-mtpe-n1-pr33778 against spec-mtpe-n1 0.9888; tokens spec-mtpe-n2-pr33778 against spec-mtpe-n2 1.0080; choice spec-mtpe-n1 against spec-mtpe-n2 0.9897; choice spec-mtpe-n1-pr33778 against spec-mtpe-n2-pr33778 0.9654
  - summarization: known negative baseline-pr33778 against baseline 0.9994; positive spec-mtpe-n1 1.3311; positive spec-mtpe-n2 1.4262; positive spec-mtpe-n1-pr33778 1.3259; positive spec-mtpe-n2-pr33778 1.4350; effect depth 1 0.9961; effect depth 2 1.0062; tokens spec-mtpe-n1-pr33778 against spec-mtpe-n1 0.9938; tokens spec-mtpe-n2-pr33778 against spec-mtpe-n2 1.0071; choice spec-mtpe-n1 against spec-mtpe-n2 0.9334; choice spec-mtpe-n1-pr33778 against spec-mtpe-n2-pr33778 0.9240
- over only the prompts whose every request reached 512 tokens: 3600 requests, 49 prompts left out; known negative baseline-pr33778 against baseline: not reached; positive spec-mtpe-n1: not reached; positive spec-mtpe-n2: not reached; positive spec-mtpe-n1-pr33778: not reached; positive spec-mtpe-n2-pr33778: not reached; effect depth 1: not reached; effect depth 2: not reached; tokens spec-mtpe-n1-pr33778 against spec-mtpe-n1: not reached; tokens spec-mtpe-n2-pr33778 against spec-mtpe-n2: not reached; choice spec-mtpe-n1 against spec-mtpe-n2: not reached; choice spec-mtpe-n1-pr33778 against spec-mtpe-n2-pr33778: not reached; known negative baseline-pr33778 against baseline 0.9995; positive spec-mtpe-n1 1.2756; positive spec-mtpe-n2 1.3012; positive spec-mtpe-n1-pr33778 1.2698; positive spec-mtpe-n2-pr33778 1.3158; effect depth 1 0.9954; effect depth 2 1.0112; tokens spec-mtpe-n1-pr33778 against spec-mtpe-n1 0.9935; tokens spec-mtpe-n2-pr33778 against spec-mtpe-n2 1.0107; choice spec-mtpe-n1 against spec-mtpe-n2 0.9803; choice spec-mtpe-n1-pr33778 against spec-mtpe-n2-pr33778 0.9650
- without requests answered in a retry round: 3600 requests, 0 prompts left out; every verdict the same; known negative baseline-pr33778 against baseline 0.9996; positive spec-mtpe-n1 1.3073; positive spec-mtpe-n2 1.3698; positive spec-mtpe-n1-pr33778 1.3028; positive spec-mtpe-n2-pr33778 1.3857; effect depth 1 0.9966; effect depth 2 1.0116; tokens spec-mtpe-n1-pr33778 against spec-mtpe-n1 0.9949; tokens spec-mtpe-n2-pr33778 against spec-mtpe-n2 1.0117; choice spec-mtpe-n1 against spec-mtpe-n2 0.9543; choice spec-mtpe-n1-pr33778 against spec-mtpe-n2-pr33778 0.9402
- baseline, decode windows: SM 1920 MHz, 353 W, power cap in 76 of 1927 samples
- spec-mtpe-n1, decode windows: SM 1918 MHz, 358 W, power cap in 62 of 1509 samples
- spec-mtpe-n2, decode windows: SM 1918 MHz, 370 W, power cap in 66 of 1470 samples
- baseline-pr33778, decode windows: SM 1919 MHz, 353 W, power cap in 82 of 1930 samples
- spec-mtpe-n1-pr33778, decode windows: SM 1919 MHz, 358 W, power cap in 71 of 1516 samples
- spec-mtpe-n2-pr33778, decode windows: SM 1917 MHz, 367 W, power cap in 82 of 1457 samples
