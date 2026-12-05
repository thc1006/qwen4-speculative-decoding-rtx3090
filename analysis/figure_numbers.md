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
