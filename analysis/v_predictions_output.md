# Phase V: the figures its registration rests on

Printed by `python3 analysis/v_predictions.py`. Planning: 9.4 h of arm-runs and the gaps between them; session allowance 0.44 %.

## Repeated responses in flight (Phases S, R and P; MTP arms)

- A looped request decodes +7.4 % against the same prompt's other requests in the same run and arm (42 requests), and holds 2.4 % of its arm-run's tokens.
- An arm-run with a loop differs from the same arm's arm-runs without one by +0.07 % (37 arm-runs).
- Over Phase S's 9 comparisons in flight, every sub-block against the sub-blocks without a loop differ by +0.01 % on average, 0.21 % at most.

## The control

Its sub-blocks' log ratios are taken to spread as the widest comparison's in Phase S (0.78 %): it holds with probability 0.989.

## Comparisons

| comparison | condition | stand-ins | range | probability |
|---|---|---|---|---|
| E, depth 1 | thinking on, two requests in flight | S 1.158; R 1.162 | 1.14 to 1.18 | faster 1.00, eligible 1.00 |
| E, depth 2 | thinking on, two requests in flight | S 1.214; R 1.223 | 1.19 to 1.25 | faster 1.00, eligible 1.00 |
| E, depth 3 | thinking on, two requests in flight | S 1.159 | 1.13 to 1.19 | faster 1.00, eligible 1.00 |
| L | thinking on, two requests in flight | S 0.954; R 0.950 | 0.94 to 0.97 | shown 1.00, not shown 0.00 |
| U | thinking on, two requests in flight | S 1.048 | 1.03 to 1.06 | shown 0.00, not shown 1.00 |
| E, depth 1 | thinking on, four requests in flight | S 1.101; R 1.104 | 1.08 to 1.12 | faster 1.00, eligible 1.00 |
| E, depth 2 | thinking on, four requests in flight | S 1.179; R 1.188 | 1.15 to 1.22 | faster 1.00, eligible 1.00 |
| E, depth 3 | thinking on, four requests in flight | S 1.174 | 1.14 to 1.21 | faster 1.00, eligible 1.00 |
| L | thinking on, four requests in flight | S 0.934; R 0.929 | 0.91 to 0.95 | shown 1.00, not shown 0.00 |
| U | thinking on, four requests in flight | S 1.004 | 0.99 to 1.02 | shown 0.00, not shown 1.00 |
| E, depth 1 | thinking off, two requests in flight | S, transferred 1.179 | 1.07 to 1.30 | faster 1.00, eligible 1.00 |
| E, depth 2 | thinking off, two requests in flight | S, transferred 1.251 | 1.09 to 1.44 | faster 1.00, eligible 1.00 |
| E, depth 3 | thinking off, two requests in flight | S, transferred 1.224 | 1.03 to 1.46 | faster 1.00, eligible 0.99 |
| L | thinking off, two requests in flight | S, transferred 0.942 | 0.89 to 0.99 | shown 0.71, not shown 0.00 |
| U | thinking off, two requests in flight | S, transferred 1.022 | 0.97 to 1.08 | shown 0.00, not shown 0.94 |
| E, depth 1 | thinking off, four requests in flight | S, transferred 1.120 | 0.99 to 1.26 | faster 0.78, eligible 0.44 |
| E, depth 2 | thinking off, four requests in flight | S, transferred 1.215 | 1.04 to 1.42 | faster 1.00, eligible 1.00 |
| E, depth 3 | thinking off, four requests in flight | S, transferred 1.240 | 1.05 to 1.47 | faster 1.00, eligible 1.00 |
| L | thinking off, four requests in flight | S, transferred 0.922 | 0.88 to 0.96 | shown 1.00, not shown 0.00 |
| U | thinking off, four requests in flight | S, transferred 0.980 | 0.95 to 1.01 | shown 0.17, not shown 0.55 |

## Levels and floors

- E: 99.58 % two-sided; L and U: 98.75 % one-sided, the ends of the two-sided 97.50 % interval. Margins: 0.98 and 1.01; the control's band 0.99 to 1.01.
- A range is exp(ln g +- (1.96 sd + allowances)); a direction is predicted at probability 0.8 or more.
- Load pilot floors: 0.341 at depth 1, 0.256 at depth 2, 0.191 at depth 3.
- Error rates at the nominal levels: at most 3.125 % a condition and 12.5 % over the four.

## Precision

- The end of L's or U's interval lies about 0.79 % from its estimate at the widest spread; a true ratio of 0.97 is shown with probability 0.80.

## Depth 2 borne out

- thinking on, two requests in flight: at least 1.00 (union bound).
- thinking on, four requests in flight: at least 1.00 (union bound).
- thinking off, two requests in flight: at least 0.66 (union bound).
- thinking off, four requests in flight: at least 0.54 (union bound).

## Phase S's judged run with every sub-block kept (description)

- thinking on, two requests in flight: its rule would give depth 2.
- thinking on, four requests in flight: its rule would give depth 2.

## Predictions

1. The control holds with thinking on and with thinking off.
2. Family E: depths 1, 2 and 3 are faster than no speculation with thinking on at two and four requests in flight and with thinking off at two requests in flight; depths 2 and 3 are faster than no speculation with thinking off at four requests in flight. Not predicted: depth 1 with thinking off at four requests in flight.
3. Depth 2 over no speculation rounds to 1.19 to 1.25 with thinking on at two requests in flight; 1.15 to 1.22 with thinking on at four requests in flight; 1.09 to 1.44 with thinking off at two requests in flight; 1.04 to 1.42 with thinking off at four requests in flight.
4. Family L, depth 1 against depth 2: depth 1 shown more than 2 % slower with thinking on at two and four requests in flight and with thinking off at four requests in flight, its estimate rounding within 0.94 to 0.97 with thinking on at two requests in flight; 0.91 to 0.95 with thinking on at four requests in flight; 0.88 to 0.96 with thinking off at four requests in flight. Not predicted: with thinking off at two requests in flight.
5. Family U, depth 2 against depth 3: depth 2 not shown more than 2 % slower with thinking on at two and four requests in flight and with thinking off at two requests in flight, its estimate rounding within 1.03 to 1.06 with thinking on at two requests in flight; 0.99 to 1.02 with thinking on at four requests in flight; 0.97 to 1.08 with thinking off at two requests in flight. Not predicted: with thinking off at four requests in flight.
6. Depth 2 is borne out with thinking on at two and four requests in flight. Which depth the rule gives with thinking off is not predicted.

## Schedule

| super-block | condition | sub-block | arms, in order |
|---|---|---|---|
| 0 | aa | 0 | baseline-u4897f07-mtp1207-aa1-c4, baseline-u4897f07-mtp1207-aa2-c4 |
| 0 | c2 | 0 | spec-mtpe-n3-u4897f07-mtp1207-c2, spec-mtpe-n2-u4897f07-mtp1207-c2, baseline-u4897f07-mtp1207-c2, spec-mtpe-n1-u4897f07-mtp1207-c2 |
| 0 | c4 | 0 | baseline-u4897f07-mtp1207-c4, spec-mtpe-n3-u4897f07-mtp1207-c4, spec-mtpe-n1-u4897f07-mtp1207-c4, spec-mtpe-n2-u4897f07-mtp1207-c4 |
| 0 | c2-off | 0 | spec-mtpe-n1-u4897f07-mtp1207-think0-c2, baseline-u4897f07-mtp1207-think0-c2, spec-mtpe-n2-u4897f07-mtp1207-think0-c2, spec-mtpe-n3-u4897f07-mtp1207-think0-c2 |
| 0 | c4-off | 0 | baseline-u4897f07-mtp1207-think0-c4, spec-mtpe-n3-u4897f07-mtp1207-think0-c4, spec-mtpe-n1-u4897f07-mtp1207-think0-c4, spec-mtpe-n2-u4897f07-mtp1207-think0-c4 |
| 1 | aa-off | 0 | baseline-u4897f07-mtp1207-aa1-think0-c4, baseline-u4897f07-mtp1207-aa2-think0-c4 |
| 1 | c4 | 1 | spec-mtpe-n3-u4897f07-mtp1207-c4, spec-mtpe-n2-u4897f07-mtp1207-c4, baseline-u4897f07-mtp1207-c4, spec-mtpe-n1-u4897f07-mtp1207-c4 |
| 1 | c2-off | 1 | baseline-u4897f07-mtp1207-think0-c2, spec-mtpe-n3-u4897f07-mtp1207-think0-c2, spec-mtpe-n1-u4897f07-mtp1207-think0-c2, spec-mtpe-n2-u4897f07-mtp1207-think0-c2 |
| 1 | c4-off | 1 | spec-mtpe-n3-u4897f07-mtp1207-think0-c4, spec-mtpe-n2-u4897f07-mtp1207-think0-c4, baseline-u4897f07-mtp1207-think0-c4, spec-mtpe-n1-u4897f07-mtp1207-think0-c4 |
| 1 | c2 | 1 | spec-mtpe-n1-u4897f07-mtp1207-c2, baseline-u4897f07-mtp1207-c2, spec-mtpe-n2-u4897f07-mtp1207-c2, spec-mtpe-n3-u4897f07-mtp1207-c2 |
| 2 | aa | 1 | baseline-u4897f07-mtp1207-aa2-c4, baseline-u4897f07-mtp1207-aa1-c4 |
| 2 | c2-off | 2 | spec-mtpe-n2-u4897f07-mtp1207-think0-c2, spec-mtpe-n1-u4897f07-mtp1207-think0-c2, spec-mtpe-n3-u4897f07-mtp1207-think0-c2, baseline-u4897f07-mtp1207-think0-c2 |
| 2 | c4-off | 2 | spec-mtpe-n1-u4897f07-mtp1207-think0-c4, baseline-u4897f07-mtp1207-think0-c4, spec-mtpe-n2-u4897f07-mtp1207-think0-c4, spec-mtpe-n3-u4897f07-mtp1207-think0-c4 |
| 2 | c2 | 2 | baseline-u4897f07-mtp1207-c2, spec-mtpe-n3-u4897f07-mtp1207-c2, spec-mtpe-n1-u4897f07-mtp1207-c2, spec-mtpe-n2-u4897f07-mtp1207-c2 |
| 2 | c4 | 2 | spec-mtpe-n2-u4897f07-mtp1207-c4, spec-mtpe-n1-u4897f07-mtp1207-c4, spec-mtpe-n3-u4897f07-mtp1207-c4, baseline-u4897f07-mtp1207-c4 |
| 3 | aa-off | 1 | baseline-u4897f07-mtp1207-aa2-think0-c4, baseline-u4897f07-mtp1207-aa1-think0-c4 |
| 3 | c4-off | 3 | spec-mtpe-n2-u4897f07-mtp1207-think0-c4, spec-mtpe-n1-u4897f07-mtp1207-think0-c4, spec-mtpe-n3-u4897f07-mtp1207-think0-c4, baseline-u4897f07-mtp1207-think0-c4 |
| 3 | c2 | 3 | spec-mtpe-n2-u4897f07-mtp1207-c2, spec-mtpe-n1-u4897f07-mtp1207-c2, spec-mtpe-n3-u4897f07-mtp1207-c2, baseline-u4897f07-mtp1207-c2 |
| 3 | c4 | 3 | spec-mtpe-n1-u4897f07-mtp1207-c4, baseline-u4897f07-mtp1207-c4, spec-mtpe-n2-u4897f07-mtp1207-c4, spec-mtpe-n3-u4897f07-mtp1207-c4 |
| 3 | c2-off | 3 | spec-mtpe-n3-u4897f07-mtp1207-think0-c2, spec-mtpe-n2-u4897f07-mtp1207-think0-c2, baseline-u4897f07-mtp1207-think0-c2, spec-mtpe-n1-u4897f07-mtp1207-think0-c2 |
| 4 | aa | 2 | baseline-u4897f07-mtp1207-aa1-c4, baseline-u4897f07-mtp1207-aa2-c4 |
| 4 | c2 | 4 | spec-mtpe-n3-u4897f07-mtp1207-c2, spec-mtpe-n2-u4897f07-mtp1207-c2, baseline-u4897f07-mtp1207-c2, spec-mtpe-n1-u4897f07-mtp1207-c2 |
| 4 | c4 | 4 | spec-mtpe-n2-u4897f07-mtp1207-c4, spec-mtpe-n1-u4897f07-mtp1207-c4, spec-mtpe-n3-u4897f07-mtp1207-c4, baseline-u4897f07-mtp1207-c4 |
| 4 | c2-off | 4 | baseline-u4897f07-mtp1207-think0-c2, spec-mtpe-n3-u4897f07-mtp1207-think0-c2, spec-mtpe-n1-u4897f07-mtp1207-think0-c2, spec-mtpe-n2-u4897f07-mtp1207-think0-c2 |
| 4 | c4-off | 4 | baseline-u4897f07-mtp1207-think0-c4, spec-mtpe-n3-u4897f07-mtp1207-think0-c4, spec-mtpe-n1-u4897f07-mtp1207-think0-c4, spec-mtpe-n2-u4897f07-mtp1207-think0-c4 |
| 5 | aa-off | 2 | baseline-u4897f07-mtp1207-aa1-think0-c4, baseline-u4897f07-mtp1207-aa2-think0-c4 |
| 5 | c4 | 5 | spec-mtpe-n3-u4897f07-mtp1207-c4, spec-mtpe-n2-u4897f07-mtp1207-c4, baseline-u4897f07-mtp1207-c4, spec-mtpe-n1-u4897f07-mtp1207-c4 |
| 5 | c2-off | 5 | spec-mtpe-n3-u4897f07-mtp1207-think0-c2, spec-mtpe-n2-u4897f07-mtp1207-think0-c2, baseline-u4897f07-mtp1207-think0-c2, spec-mtpe-n1-u4897f07-mtp1207-think0-c2 |
| 5 | c4-off | 5 | spec-mtpe-n1-u4897f07-mtp1207-think0-c4, baseline-u4897f07-mtp1207-think0-c4, spec-mtpe-n2-u4897f07-mtp1207-think0-c4, spec-mtpe-n3-u4897f07-mtp1207-think0-c4 |
| 5 | c2 | 5 | baseline-u4897f07-mtp1207-c2, spec-mtpe-n3-u4897f07-mtp1207-c2, spec-mtpe-n1-u4897f07-mtp1207-c2, spec-mtpe-n2-u4897f07-mtp1207-c2 |
| 6 | aa | 3 | baseline-u4897f07-mtp1207-aa2-c4, baseline-u4897f07-mtp1207-aa1-c4 |
| 6 | c2-off | 6 | spec-mtpe-n1-u4897f07-mtp1207-think0-c2, baseline-u4897f07-mtp1207-think0-c2, spec-mtpe-n2-u4897f07-mtp1207-think0-c2, spec-mtpe-n3-u4897f07-mtp1207-think0-c2 |
| 6 | c4-off | 6 | spec-mtpe-n2-u4897f07-mtp1207-think0-c4, spec-mtpe-n1-u4897f07-mtp1207-think0-c4, spec-mtpe-n3-u4897f07-mtp1207-think0-c4, baseline-u4897f07-mtp1207-think0-c4 |
| 6 | c2 | 6 | spec-mtpe-n2-u4897f07-mtp1207-c2, spec-mtpe-n1-u4897f07-mtp1207-c2, spec-mtpe-n3-u4897f07-mtp1207-c2, baseline-u4897f07-mtp1207-c2 |
| 6 | c4 | 6 | spec-mtpe-n1-u4897f07-mtp1207-c4, baseline-u4897f07-mtp1207-c4, spec-mtpe-n2-u4897f07-mtp1207-c4, spec-mtpe-n3-u4897f07-mtp1207-c4 |
| 7 | aa-off | 3 | baseline-u4897f07-mtp1207-aa2-think0-c4, baseline-u4897f07-mtp1207-aa1-think0-c4 |
| 7 | c4-off | 7 | spec-mtpe-n3-u4897f07-mtp1207-think0-c4, spec-mtpe-n2-u4897f07-mtp1207-think0-c4, baseline-u4897f07-mtp1207-think0-c4, spec-mtpe-n1-u4897f07-mtp1207-think0-c4 |
| 7 | c2 | 7 | spec-mtpe-n1-u4897f07-mtp1207-c2, baseline-u4897f07-mtp1207-c2, spec-mtpe-n2-u4897f07-mtp1207-c2, spec-mtpe-n3-u4897f07-mtp1207-c2 |
| 7 | c4 | 7 | baseline-u4897f07-mtp1207-c4, spec-mtpe-n3-u4897f07-mtp1207-c4, spec-mtpe-n1-u4897f07-mtp1207-c4, spec-mtpe-n2-u4897f07-mtp1207-c4 |
| 7 | c2-off | 7 | spec-mtpe-n2-u4897f07-mtp1207-think0-c2, spec-mtpe-n1-u4897f07-mtp1207-think0-c2, spec-mtpe-n3-u4897f07-mtp1207-think0-c2, baseline-u4897f07-mtp1207-think0-c2 |
