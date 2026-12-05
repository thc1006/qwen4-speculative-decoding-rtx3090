<!-- written by analysis/plot.py -->

plot_l2_placement

| placement | tg128 mean | tg128 range | pp512 mean | pp512 range |
|---|---|---|---|---|
| Copied into process memory (`--load-mode none`) | 134.13 | 133.82 to 134.42 | 4,774.75 | 4,678.74 to 4,820.59 |
| Mapped, rows read on demand (`--lazy-mode on`) | 118.19 | 115.97 to 119.82 | 2,025.73 | 1,693.10 to 2,142.05 |
| Mapped, prefetched at load (`--lazy-mode off`) | 113.49 | 109.66 to 114.91 | 1,733.60 | 1,458.17 to 1,891.00 |

plot_l3_interference

| condition | tg128, % | 90 % interval | within 1 %? | pp512, % | 90 % interval | within 2 %? |
|---|---|---|---|---|---|---|
| N2, idle, second reference | 0.0 | −0.2 to +0.1 | yes | +0.1 | −0.2 to +0.4 | yes |
| C, 3 CPU workers, 8–10 | 0.0 | −0.2 to +0.2 | yes | −0.2 | −0.5 to +0.2 | yes |
| M, memory bandwidth, 8–10 | −0.7 | −0.8 to −0.5 | yes | −3.0 | −4.6 to −1.4 | not shown |
| R, repo's tests, 8–10 | −0.1 | −0.2 to 0.0 | yes | −1.5 | −2.9 to −0.2 | not shown |
| T0, GPU sampler stopped | −0.2 | −0.2 to −0.1 | yes | −1.3 | −2.4 to −0.2 | not shown |
| W, 20 % of vCPU 7 | 0.0 | −0.1 to +0.1 | yes | −4.4 | −6.0 to −2.6 | below |
| P, 8 CPU workers, 0–7 | −8.9 | −9.3 to −8.6 | below | −11.7 | −13.8 to −9.5 | below |

plot_l3_repetitions

| conditions | repetitions | below the cut | invocations with one or more below | lowest |
|---|---|---|---|---|
| N, N2, C | 150 | 0 | 0 of 30 | 4,616 |
| M, R, T0 | 150 | 13 | 10 of 30 | 3,726 |
| W, P | 100 | 43 | 17 of 20 | 3,680 |

Cut: 4,372.7 tok/s.

plot_a_depth

| depth | ratio to no speculation | 98.75 % interval | predicted range | acceptance | assumed acceptance |
|---|---|---|---|---|---|
| 1 (chosen) | 1.3058 | 1.2780 to 1.3341 | 0.97 to 1.25 | 0.798 | 0.84 to 0.94 |
| 2 | 1.3536 | 1.2998 to 1.4096 | 0.96 to 1.33 | 0.581 | 0.63 to 0.73 |
| 3 | 1.2520 | 1.1918 to 1.3152 | 0.84 to 1.23 | 0.427 | 0.45 to 0.55 |
| 4 | 1.1366 | 1.0770 to 1.1994 | 0.71 to 1.11 | 0.319 | 0.33 to 0.43 |

plot_b_depth

| depth | test | q8_0 kept | 95 % interval | f16 kept | 95 % interval |
|---|---|---|---|---|---|
| 16,384 | tg128 | 0.8730 | 0.8713 to 0.8747 | 0.9409 | 0.9386 to 0.9432 |
| 32,768 | tg128 | 0.7861 | 0.7837 to 0.7885 | 0.9187 | 0.9170 to 0.9204 |
| 65,536 | tg128 | 0.6498 | 0.6483 to 0.6514 | 0.8735 | 0.8711 to 0.8760 |
| 131,072 | tg128 | 0.4832 | 0.4820 to 0.4843 | 0.8032 | 0.8011 to 0.8053 |
| 16,384 | pp512 | 0.8157 | 0.8057 to 0.8258 | 0.8230 | 0.8200 to 0.8261 |
| 32,768 | pp512 | 0.8359 | 0.8326 to 0.8392 | 0.8440 | 0.8404 to 0.8477 |
| 65,536 | pp512 | 0.7735 | 0.7278 to 0.8221 | 0.7534 | 0.7329 to 0.7746 |
| 131,072 | pp512 | 0.6585 | 0.6537 to 0.6633 | 0.6738 | 0.6629 to 0.6848 |
