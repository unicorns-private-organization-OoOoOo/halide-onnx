# Stage-order screening: m1-validation

32 scenes, 96 frames per order. Scene value = mean over its frames; table cells = mean over scenes with a 95 % bootstrap interval (10,000 resamples of scenes). Differences are paired against the baseline `F` (formation alone, same A0).

## Findings (validation split: Stick S2, 32 scenes × 3 frames)

- **Safety:** no order produced non-finite, negative or over-peak channels; the per-channel ray limit holds. F and D>F stay within the 10 % brightness budget. **Every order with E exceeds it on 51–52 of 96 frames**, because A0 is frozen while E raises mean luminance. E has to be budget-coupled to F, which is the state-awareness this project targets.
- **D is almost inactive on this title.** Stick S2 is grainy: the 19×19 range is above 4 codes almost everywhere, so the gate stays mostly closed. Detail gains match F to 1e-8, but D>F is not image-wide identical: flat step Δ −0.007, flicker 0.009, and scene 49 flicker 0.28. Ordering D cannot be judged on validation; the train titles with flat regions (Spider-Man dark scenes, Beekeeper) are needed.
- **E before F vs after F:** F>E gives more detail (s2 1.35 vs 1.29, midtones 1.39 vs 1.26). It costs more on halo p99 (12.7 vs 8.9 codes), flat step p99 (+1.8 vs +0.2), flicker (3.1 vs 2.1 codes), budget use (+0.19 vs +0.08) and max channel (+125 vs +12 nits). Its mean per-frame halo maximum is lower (49 vs 56). Orthogonal energy is 0.0340 vs 0.0345. The order comparison uses nominal gains, not matched achieved detail, so it is a screening result, not an order decision.
- **The split Es is a middle point:** detail 1.30, the lowest orthogonal energy (0.028), the lowest halo maximum (43.9), and budget use +0.12.
- **Coverage gaps:** flat noise has no scene with ≥256 eroded flat pixels, and contour is measured on only 12 of 32 scenes. These metrics are uninformative on this title.
- **Shortlist for M2:** E>F (artefact-lean), D>Es>F>Es (balanced), F>E (detail-max). D placement is deferred to a title where D is active.
- CPU time per 1080p frame (float64 NumPy reference, not representative of throughput): F 17.3 s, D 2.1 s, E_pre 3.7 s, E_post 3.9 s. The split order costs 27.0 s against 17.3 s for F alone.

## Safety

| Order | Frames | Non-finite | Negative | Channel > peak | Over budget |
|---|---|---|---|---|---|
| F | 96 | 0 | 0 | 0 | 0 |
| D>F | 96 | 0 | 0 | 0 | 0 |
| E>F | 96 | 0 | 0 | 0 | 51 |
| F>E | 96 | 0 | 0 | 0 | 52 |
| D>E>F | 96 | 0 | 0 | 0 | 51 |
| E>D>F | 96 | 0 | 0 | 0 | 51 |
| D>F>E | 96 | 0 | 0 | 0 | 52 |
| D>Es>F>Es | 96 | 0 | 0 | 0 | 51 |

## Metrics (mean over scenes, 95 % CI)

### detail gain, fine (s1) — better: higher

| Order | Mean [95 % CI] | Δ vs F [95 % CI] | Scenes |
|---|---|---|---|
| F | 1 [1, 1] | +0 [+0, +0] | 32 |
| D>F | 1 [1, 1] | +1.012e-10 [-2.082e-17, +3.036e-10] | 32 |
| E>F | 1.309 [1.298, 1.322] | +0.3092 [+0.2979, +0.3213] | 32 |
| F>E | 1.414 [1.399, 1.431] | +0.4144 [+0.3994, +0.4312] | 32 |
| D>E>F | 1.309 [1.298, 1.322] | +0.3092 [+0.2982, +0.3217] | 32 |
| E>D>F | 1.309 [1.298, 1.322] | +0.3092 [+0.2979, +0.3212] | 32 |
| D>F>E | 1.414 [1.399, 1.431] | +0.4145 [+0.3999, +0.4307] | 32 |
| D>Es>F>Es | 1.34 [1.327, 1.354] | +0.3398 [+0.3269, +0.3541] | 32 |

### detail gain (s2) — better: higher

| Order | Mean [95 % CI] | Δ vs F [95 % CI] | Scenes |
|---|---|---|---|
| F | 1 [1, 1] | +0 [+0, +0] | 32 |
| D>F | 1 [1, 1] | -1.954e-08 [-5.861e-08, +8.465e-16] | 32 |
| E>F | 1.293 [1.268, 1.318] | +0.2933 [+0.2683, +0.3173] | 32 |
| F>E | 1.346 [1.314, 1.377] | +0.3463 [+0.3142, +0.3777] | 32 |
| D>E>F | 1.293 [1.268, 1.318] | +0.2933 [+0.2679, +0.317] | 32 |
| E>D>F | 1.293 [1.268, 1.317] | +0.2933 [+0.2681, +0.3169] | 32 |
| D>F>E | 1.346 [1.316, 1.377] | +0.3463 [+0.3151, +0.3768] | 32 |
| D>Es>F>Es | 1.299 [1.272, 1.325] | +0.299 [+0.2719, +0.3257] | 32 |

### detail gain, coarse (s4) — better: higher

| Order | Mean [95 % CI] | Δ vs F [95 % CI] | Scenes |
|---|---|---|---|
| F | 1 [1, 1] | +0 [+0, +0] | 32 |
| D>F | 1 [1, 1] | -4.763e-07 [-1.429e-06, -2.696e-15] | 32 |
| E>F | 1.119 [1.098, 1.143] | +0.119 [+0.09911, +0.1415] | 32 |
| F>E | 1.145 [1.124, 1.167] | +0.1447 [+0.1233, +0.1673] | 32 |
| D>E>F | 1.119 [1.099, 1.143] | +0.119 [+0.09894, +0.1416] | 32 |
| E>D>F | 1.119 [1.099, 1.142] | +0.119 [+0.09932, +0.1426] | 32 |
| D>F>E | 1.145 [1.124, 1.167] | +0.1447 [+0.1238, +0.1671] | 32 |
| D>Es>F>Es | 1.121 [1.102, 1.143] | +0.1215 [+0.1025, +0.143] | 32 |

### detail orthogonal energy (s2) — better: lower

| Order | Mean [95 % CI] | Δ vs F [95 % CI] | Scenes |
|---|---|---|---|
| F | 0 [0, 0] | +0 [+0, +0] | 32 |
| D>F | 4.576e-11 [4.946e-27, 1.373e-10] | +4.576e-11 [+4.907e-27, +1.373e-10] | 32 |
| E>F | 0.03448 [0.0304, 0.0385] | +0.03448 [+0.03043, +0.03849] | 32 |
| F>E | 0.03403 [0.02979, 0.03848] | +0.03403 [+0.02974, +0.03848] | 32 |
| D>E>F | 0.03448 [0.03042, 0.03839] | +0.03448 [+0.03042, +0.03843] | 32 |
| E>D>F | 0.03448 [0.03044, 0.03843] | +0.03448 [+0.03037, +0.03851] | 32 |
| D>F>E | 0.03403 [0.02981, 0.03839] | +0.03403 [+0.02973, +0.03842] | 32 |
| D>Es>F>Es | 0.0284 [0.02507, 0.0318] | +0.0284 [+0.02496, +0.03184] | 32 |

### detail gain s2, shadows — better: higher

| Order | Mean [95 % CI] | Δ vs F [95 % CI] | Scenes |
|---|---|---|---|
| F | 1 [1, 1] | +0 [+0, +0] | 29 |
| D>F | 1 [1, 1] | -2.68e-17 [-6.891e-17, +1.149e-17] | 29 |
| E>F | 1.299 [1.272, 1.323] | +0.2995 [+0.2719, +0.3224] | 29 |
| F>E | 1.309 [1.277, 1.334] | +0.3087 [+0.2765, +0.3354] | 29 |
| D>E>F | 1.299 [1.272, 1.322] | +0.2995 [+0.2719, +0.3223] | 29 |
| E>D>F | 1.299 [1.271, 1.322] | +0.2995 [+0.2719, +0.3224] | 29 |
| D>F>E | 1.309 [1.277, 1.335] | +0.3087 [+0.2769, +0.3352] | 29 |
| D>Es>F>Es | 1.281 [1.253, 1.305] | +0.281 [+0.2527, +0.3045] | 29 |

### detail gain s2, midtones — better: higher

| Order | Mean [95 % CI] | Δ vs F [95 % CI] | Scenes |
|---|---|---|---|
| F | 1 [1, 1] | +0 [+0, +0] | 32 |
| D>F | 1 [1, 1] | +1.388e-16 [-5.551e-17, +4.441e-16] | 32 |
| E>F | 1.259 [1.238, 1.283] | +0.2591 [+0.2377, +0.2819] | 32 |
| F>E | 1.385 [1.363, 1.408] | +0.3848 [+0.3631, +0.4089] | 32 |
| D>E>F | 1.259 [1.238, 1.282] | +0.2591 [+0.2379, +0.2827] | 32 |
| E>D>F | 1.259 [1.238, 1.282] | +0.2591 [+0.2383, +0.2827] | 32 |
| D>F>E | 1.385 [1.364, 1.408] | +0.3848 [+0.363, +0.4083] | 32 |
| D>Es>F>Es | 1.304 [1.283, 1.327] | +0.304 [+0.283, +0.3275] | 32 |

### detail gain s2, highlights — better: higher

| Order | Mean [95 % CI] | Δ vs F [95 % CI] | Scenes |
|---|---|---|---|
| F | 1 [1, 1] | +0 [+0, +0] | 24 |
| D>F | 1 [1, 1] | +4.348e-16 [-4.163e-16, +1.457e-15] | 24 |
| E>F | 1.225 [1.187, 1.266] | +0.2254 [+0.1877, +0.2668] | 24 |
| F>E | 1.295 [1.248, 1.343] | +0.2945 [+0.2481, +0.3425] | 24 |
| D>E>F | 1.225 [1.188, 1.268] | +0.2254 [+0.1885, +0.2661] | 24 |
| E>D>F | 1.225 [1.188, 1.266] | +0.2254 [+0.1882, +0.2662] | 24 |
| D>F>E | 1.295 [1.247, 1.34] | +0.2945 [+0.2478, +0.3413] | 24 |
| D>Es>F>Es | 1.25 [1.209, 1.294] | +0.2505 [+0.2088, +0.2942] | 24 |

### contour steps per 1000 flat px — better: lower

| Order | Mean [95 % CI] | Δ vs F [95 % CI] | Scenes |
|---|---|---|---|
| F | 8.629 [3.333, 14.29] | +0 [+0, +0] | 12 |
| D>F | 8.629 [3.273, 14.34] | +0 [+0, +0] | 12 |
| E>F | 8.629 [3.333, 14.23] | +0 [+0, +0] | 12 |
| F>E | 7.608 [2.572, 12.96] | -1.02 [-2.832, +0] | 12 |
| D>E>F | 8.629 [3.333, 14.26] | +0 [+0, +0] | 12 |
| E>D>F | 8.629 [3.273, 14.26] | +0 [+0, +0] | 12 |
| D>F>E | 7.608 [2.572, 13.18] | -1.02 [-2.946, +0] | 12 |
| D>Es>F>Es | 7.608 [2.572, 13] | -1.02 [-2.832, +0] | 12 |

### flat step p99 (PQ codes) — better: lower

| Order | Mean [95 % CI] | Δ vs F [95 % CI] | Scenes |
|---|---|---|---|
| F | 5.26 [4.031, 6.585] | +0 [+0, +0] | 27 |
| D>F | 5.253 [3.992, 6.582] | -0.006995 [-0.01786, -4.27e-05] | 27 |
| E>F | 5.438 [4.167, 6.792] | +0.1788 [+0.04149, +0.3765] | 27 |
| F>E | 7.103 [5.283, 9.032] | +1.843 [+1.257, +2.481] | 27 |
| D>E>F | 5.432 [4.125, 6.747] | +0.1721 [+0.03342, +0.3707] | 27 |
| E>D>F | 5.432 [4.141, 6.749] | +0.1724 [+0.03484, +0.3728] | 27 |
| D>F>E | 7.088 [5.318, 8.923] | +1.828 [+1.237, +2.466] | 27 |
| D>Es>F>Es | 6.083 [4.597, 7.613] | +0.8234 [+0.5332, +1.126] | 27 |

### flat noise (PQ codes) — better: lower

| Order | Mean [95 % CI] | Δ vs F [95 % CI] | Scenes |
|---|---|---|---|
| F | n/a | n/a | 0 |
| D>F | n/a | n/a | 0 |
| E>F | n/a | n/a | 0 |
| F>E | n/a | n/a | 0 |
| D>E>F | n/a | n/a | 0 |
| E>D>F | n/a | n/a | 0 |
| D>F>E | n/a | n/a | 0 |
| D>Es>F>Es | n/a | n/a | 0 |

### halo overshoot p99 (PQ codes) — better: lower

| Order | Mean [95 % CI] | Δ vs F [95 % CI] | Scenes |
|---|---|---|---|
| F | 0 [0, 0] | +0 [+0, +0] | 32 |
| D>F | 0 [0, 0] | +0 [+0, +0] | 32 |
| E>F | 8.894 [7.882, 9.926] | +8.894 [+7.873, +9.962] | 32 |
| F>E | 12.71 [11.52, 13.73] | +12.71 [+11.55, +13.73] | 32 |
| D>E>F | 8.894 [7.914, 9.937] | +8.894 [+7.871, +9.937] | 32 |
| E>D>F | 8.894 [7.889, 9.935] | +8.894 [+7.874, +9.936] | 32 |
| D>F>E | 12.71 [11.54, 13.75] | +12.71 [+11.55, +13.75] | 32 |
| D>Es>F>Es | 9.281 [8.33, 10.16] | +9.281 [+8.363, +10.17] | 32 |

### halo overshoot max (PQ codes) — better: lower

| Order | Mean [95 % CI] | Δ vs F [95 % CI] | Scenes |
|---|---|---|---|
| F | 0 [0, 0] | +0 [+0, +0] | 32 |
| D>F | 1.102e-11 [1.011e-11, 1.186e-11] | +1.102e-11 [+1.012e-11, +1.188e-11] | 32 |
| E>F | 56.1 [51.31, 60.49] | +56.1 [+51.18, +60.41] | 32 |
| F>E | 49.11 [47.36, 50.85] | +49.11 [+47.37, +50.85] | 32 |
| D>E>F | 56.1 [51.26, 60.47] | +56.1 [+51.17, +60.38] | 32 |
| E>D>F | 56.1 [51.18, 60.49] | +56.1 [+51.17, +60.41] | 32 |
| D>F>E | 49.11 [47.36, 50.83] | +49.11 [+47.38, +50.85] | 32 |
| D>Es>F>Es | 43.86 [41.16, 46.18] | +43.86 [+41.22, +46.23] | 32 |

### drift, frame mean (nits) — better: zero

| Order | Mean [95 % CI] | Δ vs F [95 % CI] | Scenes |
|---|---|---|---|
| F | 0 [0, 0] | +0 [+0, +0] | 32 |
| D>F | -9.669e-07 [-2.908e-06, 1.067e-08] | -9.669e-07 [-2.908e-06, +1.08e-08] | 32 |
| E>F | 0.1489 [0.1154, 0.187] | +0.1489 [+0.114, +0.1869] | 32 |
| F>E | 0.3975 [0.308, 0.4954] | +0.3975 [+0.3079, +0.4963] | 32 |
| D>E>F | 0.1489 [0.1144, 0.1874] | +0.1489 [+0.1147, +0.1868] | 32 |
| E>D>F | 0.1489 [0.1144, 0.1881] | +0.1489 [+0.1148, +0.1879] | 32 |
| D>F>E | 0.3975 [0.3104, 0.495] | +0.3975 [+0.3087, +0.4928] | 32 |
| D>Es>F>Es | 0.2439 [0.1901, 0.3043] | +0.2439 [+0.1889, +0.304] | 32 |

### drift, low-pass MAD (nits) — better: lower

| Order | Mean [95 % CI] | Δ vs F [95 % CI] | Scenes |
|---|---|---|---|
| F | 0 [0, 0] | +0 [+0, +0] | 32 |
| D>F | 1.002e-06 [9.303e-09, 2.952e-06] | +1.002e-06 [+1.041e-08, +2.958e-06] | 32 |
| E>F | 0.1731 [0.139, 0.2096] | +0.1731 [+0.1395, +0.2096] | 32 |
| F>E | 0.4159 [0.3272, 0.5098] | +0.4159 [+0.3289, +0.5087] | 32 |
| D>E>F | 0.1731 [0.1396, 0.2105] | +0.1731 [+0.1391, +0.2098] | 32 |
| E>D>F | 0.1731 [0.1397, 0.2105] | +0.1731 [+0.1398, +0.2105] | 32 |
| D>F>E | 0.4159 [0.3299, 0.5105] | +0.4159 [+0.3272, +0.5119] | 32 |
| D>Es>F>Es | 0.2601 [0.2069, 0.3188] | +0.2601 [+0.2066, +0.3178] | 32 |

### brightness budget use (1 = limit) — better: lower

| Order | Mean [95 % CI] | Δ vs F [95 % CI] | Scenes |
|---|---|---|---|
| F | 0.7275 [0.6054, 0.8399] | +0 [+0, +0] | 32 |
| D>F | 0.7275 [0.6055, 0.8402] | -3.402e-06 [-1.021e-05, +2.959e-09] | 32 |
| E>F | 0.8026 [0.6992, 0.9043] | +0.07514 [+0.05517, +0.09737] | 32 |
| F>E | 0.9184 [0.8146, 1.018] | +0.1909 [+0.1482, +0.237] | 32 |
| D>E>F | 0.8026 [0.6963, 0.902] | +0.07514 [+0.05559, +0.09714] | 32 |
| E>D>F | 0.8026 [0.6927, 0.9009] | +0.07514 [+0.05488, +0.0973] | 32 |
| D>F>E | 0.9184 [0.8143, 1.017] | +0.1909 [+0.1477, +0.2359] | 32 |
| D>Es>F>Es | 0.8452 [0.7382, 0.9443] | +0.1177 [+0.09148, +0.147] | 32 |

### max channel (nits) — better: lower

| Order | Mean [95 % CI] | Δ vs F [95 % CI] | Scenes |
|---|---|---|---|
| F | 476.5 [417.2, 536.1] | +0 [+0, +0] | 32 |
| D>F | 476.5 [417.8, 535.2] | +3.73e-14 [+1.243e-14, +6.75e-14] | 32 |
| E>F | 488.9 [428, 550] | +12.39 [+5.572, +20.9] | 32 |
| F>E | 601.4 [530, 674.5] | +124.9 [+101, +150.5] | 32 |
| D>E>F | 488.9 [428.6, 548.1] | +12.39 [+5.593, +20.81] | 32 |
| E>D>F | 488.9 [429.6, 549.1] | +12.39 [+5.453, +20.54] | 32 |
| D>F>E | 601.4 [530, 672.8] | +124.9 [+101.2, +149.8] | 32 |
| D>Es>F>Es | 533.4 [469.4, 598.1] | +56.96 [+45.78, +69.31] | 32 |

### chroma ratio, median — better: one

| Order | Mean [95 % CI] | Δ vs F [95 % CI] | Scenes |
|---|---|---|---|
| F | 1 [1, 1] | +0 [+0, +0] | 32 |
| D>F | 1 [1, 1] | +0 [+0, +0] | 32 |
| E>F | 1 [1, 1] | +0 [+0, +0] | 32 |
| F>E | 1 [1, 1] | +0 [+0, +0] | 32 |
| D>E>F | 1 [1, 1] | +0 [+0, +0] | 32 |
| E>D>F | 1 [1, 1] | +0 [+0, +0] | 32 |
| D>F>E | 1 [1, 1] | +0 [+0, +0] | 32 |
| D>Es>F>Es | 1 [1, 1] | +0 [+0, +0] | 32 |

### chroma ratio, 5th percentile — better: one

| Order | Mean [95 % CI] | Δ vs F [95 % CI] | Scenes |
|---|---|---|---|
| F | 1 [1, 1] | +0 [+0, +0] | 32 |
| D>F | 1 [1, 1] | -1.638e-15 [-1.863e-15, -1.412e-15] | 32 |
| E>F | 1 [1, 1] | -4.646e-11 [-1.394e-10, -4.514e-15] | 32 |
| F>E | 1 [1, 1] | -3.074e-15 [-3.57e-15, -2.585e-15] | 32 |
| D>E>F | 1 [1, 1] | -4.646e-11 [-1.394e-10, -4.5e-15] | 32 |
| E>D>F | 1 [1, 1] | -4.646e-11 [-1.394e-10, -4.458e-15] | 32 |
| D>F>E | 1 [1, 1] | -3.116e-15 [-3.626e-15, -2.63e-15] | 32 |
| D>Es>F>Es | 1 [1, 1] | -1.851e-11 [-5.553e-11, -4.306e-15] | 32 |

### hue deviation p95 (deg) — better: lower

| Order | Mean [95 % CI] | Δ vs F [95 % CI] | Scenes |
|---|---|---|---|
| F | 0 [0, 0] | +0 [+0, +0] | 32 |
| D>F | 1.291e-13 [1.095e-13, 1.501e-13] | +1.291e-13 [+1.092e-13, +1.507e-13] | 32 |
| E>F | 2.043e-13 [1.747e-13, 2.345e-13] | +2.043e-13 [+1.753e-13, +2.351e-13] | 32 |
| F>E | 2.111e-13 [1.77e-13, 2.469e-13] | +2.111e-13 [+1.773e-13, +2.469e-13] | 32 |
| D>E>F | 2.04e-13 [1.747e-13, 2.345e-13] | +2.04e-13 [+1.753e-13, +2.345e-13] | 32 |
| E>D>F | 2.04e-13 [1.744e-13, 2.351e-13] | +2.04e-13 [+1.75e-13, +2.348e-13] | 32 |
| D>F>E | 2.176e-13 [1.836e-13, 2.54e-13] | +2.176e-13 [+1.839e-13, +2.534e-13] | 32 |
| D>Es>F>Es | 2.36e-13 [1.998e-13, 2.739e-13] | +2.36e-13 [+1.992e-13, +2.736e-13] | 32 |

### flicker, mean (PQ codes) — better: lower

| Order | Mean [95 % CI] | Δ vs F [95 % CI] | Scenes |
|---|---|---|---|
| F | 0 [0, 0] | +0 [+0, +0] | 32 |
| D>F | 0.008804 [4e-07, 0.02641] | +0.008804 [+4.085e-07, +0.02641] | 32 |
| E>F | 2.07 [1.8, 2.369] | +2.07 [+1.798, +2.367] | 32 |
| F>E | 3.12 [2.784, 3.459] | +3.12 [+2.783, +3.473] | 32 |
| D>E>F | 2.079 [1.812, 2.37] | +2.079 [+1.821, +2.37] | 32 |
| E>D>F | 2.076 [1.815, 2.37] | +2.076 [+1.817, +2.379] | 32 |
| D>F>E | 3.121 [2.782, 3.479] | +3.121 [+2.787, +3.475] | 32 |
| D>Es>F>Es | 2.403 [2.13, 2.69] | +2.403 [+2.133, +2.687] | 32 |

### flicker, p95 (PQ codes) — better: lower

| Order | Mean [95 % CI] | Δ vs F [95 % CI] | Scenes |
|---|---|---|---|
| F | 0 [0, 0] | +0 [+0, +0] | 32 |
| D>F | 0.0527 [3.119e-12, 0.1581] | +0.0527 [+3.112e-12, +0.1581] | 32 |
| E>F | 7.674 [6.714, 8.671] | +7.674 [+6.73, +8.643] | 32 |
| F>E | 9.007 [8.154, 9.925] | +9.007 [+8.131, +9.901] | 32 |
| D>E>F | 7.742 [6.854, 8.654] | +7.742 [+6.846, +8.675] | 32 |
| E>D>F | 7.732 [6.827, 8.645] | +7.732 [+6.845, +8.662] | 32 |
| D>F>E | 9.002 [8.137, 9.89] | +9.002 [+8.133, +9.899] | 32 |
| D>Es>F>Es | 7.543 [6.764, 8.371] | +7.543 [+6.737, +8.365] | 32 |

## Contour and noise of the baseline itself

Baseline contour density 8.63 per 1000 flat px; baseline flat noise nan PQ codes.

## Worst scenes per order

| Order | Metric | Scene (source, index) | Value |
|---|---|---|---|
| F | halo_overshoot_max | STICK - SEASON 2 (2026) - Trailer [4K Ul, 49 | 0 |
| F | halo_overshoot_max | STICK - SEASON 2 (2026) - Trailer [4K Ul, 48 | 0 |
| F | contour_density | STICK - SEASON 2 (2026) - Trailer [4K Ul, 19 | 22.5 |
| F | contour_density | STICK - SEASON 2 (2026) - Trailer [4K Ul, 41 | 21.7 |
| F | flicker_mean | STICK - SEASON 2 (2026) - Trailer [4K Ul, 49 | 0 |
| F | flicker_mean | STICK - SEASON 2 (2026) - Trailer [4K Ul, 48 | 0 |
| D>F | halo_overshoot_max | STICK - SEASON 2 (2026) - Trailer [4K Ul, 45 | 1.54e-11 |
| D>F | halo_overshoot_max | STICK - SEASON 2 (2026) - Trailer [4K Ul, 8 | 1.53e-11 |
| D>F | contour_density | STICK - SEASON 2 (2026) - Trailer [4K Ul, 19 | 22.5 |
| D>F | contour_density | STICK - SEASON 2 (2026) - Trailer [4K Ul, 41 | 21.7 |
| D>F | flicker_mean | STICK - SEASON 2 (2026) - Trailer [4K Ul, 49 | 0.282 |
| D>F | flicker_mean | STICK - SEASON 2 (2026) - Trailer [4K Ul, 12 | 3.27e-05 |
| E>F | halo_overshoot_max | STICK - SEASON 2 (2026) - Trailer [4K Ul, 27 | 73.7 |
| E>F | halo_overshoot_max | STICK - SEASON 2 (2026) - Trailer [4K Ul, 3 | 70.9 |
| E>F | contour_density | STICK - SEASON 2 (2026) - Trailer [4K Ul, 19 | 22.5 |
| E>F | contour_density | STICK - SEASON 2 (2026) - Trailer [4K Ul, 41 | 21.7 |
| E>F | flicker_mean | STICK - SEASON 2 (2026) - Trailer [4K Ul, 27 | 5.12 |
| E>F | flicker_mean | STICK - SEASON 2 (2026) - Trailer [4K Ul, 16 | 3.04 |
| F>E | halo_overshoot_max | STICK - SEASON 2 (2026) - Trailer [4K Ul, 45 | 60.2 |
| F>E | halo_overshoot_max | STICK - SEASON 2 (2026) - Trailer [4K Ul, 27 | 57.5 |
| F>E | contour_density | STICK - SEASON 2 (2026) - Trailer [4K Ul, 19 | 21.2 |
| F>E | contour_density | STICK - SEASON 2 (2026) - Trailer [4K Ul, 47 | 20.4 |
| F>E | flicker_mean | STICK - SEASON 2 (2026) - Trailer [4K Ul, 27 | 5.84 |
| F>E | flicker_mean | STICK - SEASON 2 (2026) - Trailer [4K Ul, 16 | 4.91 |
| D>E>F | halo_overshoot_max | STICK - SEASON 2 (2026) - Trailer [4K Ul, 27 | 73.7 |
| D>E>F | halo_overshoot_max | STICK - SEASON 2 (2026) - Trailer [4K Ul, 3 | 70.9 |
| D>E>F | contour_density | STICK - SEASON 2 (2026) - Trailer [4K Ul, 19 | 22.5 |
| D>E>F | contour_density | STICK - SEASON 2 (2026) - Trailer [4K Ul, 41 | 21.7 |
| D>E>F | flicker_mean | STICK - SEASON 2 (2026) - Trailer [4K Ul, 27 | 5.12 |
| D>E>F | flicker_mean | STICK - SEASON 2 (2026) - Trailer [4K Ul, 16 | 3.04 |
| E>D>F | halo_overshoot_max | STICK - SEASON 2 (2026) - Trailer [4K Ul, 27 | 73.7 |
| E>D>F | halo_overshoot_max | STICK - SEASON 2 (2026) - Trailer [4K Ul, 3 | 70.9 |
| E>D>F | contour_density | STICK - SEASON 2 (2026) - Trailer [4K Ul, 19 | 22.5 |
| E>D>F | contour_density | STICK - SEASON 2 (2026) - Trailer [4K Ul, 41 | 21.7 |
| E>D>F | flicker_mean | STICK - SEASON 2 (2026) - Trailer [4K Ul, 27 | 5.12 |
| E>D>F | flicker_mean | STICK - SEASON 2 (2026) - Trailer [4K Ul, 16 | 3.04 |
| D>F>E | halo_overshoot_max | STICK - SEASON 2 (2026) - Trailer [4K Ul, 45 | 60.2 |
| D>F>E | halo_overshoot_max | STICK - SEASON 2 (2026) - Trailer [4K Ul, 27 | 57.5 |
| D>F>E | contour_density | STICK - SEASON 2 (2026) - Trailer [4K Ul, 19 | 21.2 |
| D>F>E | contour_density | STICK - SEASON 2 (2026) - Trailer [4K Ul, 47 | 20.4 |
| D>F>E | flicker_mean | STICK - SEASON 2 (2026) - Trailer [4K Ul, 27 | 5.84 |
| D>F>E | flicker_mean | STICK - SEASON 2 (2026) - Trailer [4K Ul, 16 | 4.91 |
| D>Es>F>Es | halo_overshoot_max | STICK - SEASON 2 (2026) - Trailer [4K Ul, 38 | 53.4 |
| D>Es>F>Es | halo_overshoot_max | STICK - SEASON 2 (2026) - Trailer [4K Ul, 27 | 53.2 |
| D>Es>F>Es | contour_density | STICK - SEASON 2 (2026) - Trailer [4K Ul, 19 | 21.2 |
| D>Es>F>Es | contour_density | STICK - SEASON 2 (2026) - Trailer [4K Ul, 47 | 20.4 |
| D>Es>F>Es | flicker_mean | STICK - SEASON 2 (2026) - Trailer [4K Ul, 27 | 5.08 |
| D>Es>F>Es | flicker_mean | STICK - SEASON 2 (2026) - Trailer [4K Ul, 16 | 3.7 |

## CPU time per frame (float64 NumPy reference, seconds)

This run's records summed every order's stage calls into one dict. The numbers below divide by the call count per frame (F 8, D 5, E_pre 4, E_post 3). `run_orders.py` now times each order separately.

| Order | D | E_pre | F | E_post | Total |
|---|---|---|---|---|---|
| F | – | – | 17.32 | – | 17.32 |
| D>F | 2.06 | – | 17.32 | – | 19.38 |
| E>F | – | 3.70 | 17.32 | – | 21.01 |
| F>E | – | – | 17.32 | 3.90 | 21.22 |
| D>E>F | 2.06 | 3.70 | 17.32 | – | 23.08 |
| E>D>F | 2.06 | 3.70 | 17.32 | – | 23.08 |
| D>F>E | 2.06 | – | 17.32 | 3.90 | 23.28 |
| D>Es>F>Es | 2.06 | 3.70 | 17.32 | 3.90 | 26.98 |
