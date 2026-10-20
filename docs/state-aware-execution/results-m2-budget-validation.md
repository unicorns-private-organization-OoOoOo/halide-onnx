# Stage-order screening: m2-budget-validation

32 scenes, 96 frames per order. Scene value = mean over its frames; table cells = mean over scenes with a 95 % bootstrap interval (10,000 resamples of scenes). Differences are paired against the baseline `F` (formation alone, same A0).

## Safety

| Order | Frames | Non-finite | Negative | Channel > peak | Over budget |
|---|---|---|---|---|---|
| F | 96 | 0 | 0 | 0 | 0 |
| E>F / frozen | 96 | 0 | 0 | 0 | 51 |
| E>F / native | 96 | 0 | 0 | 0 | 51 |
| E>F / common | 96 | 0 | 0 | 0 | 0 |
| E>F / common-uniform | 96 | 0 | 0 | 0 | 0 |
| F>E / frozen | 96 | 0 | 0 | 0 | 52 |
| F>E / native | 96 | 0 | 0 | 0 | 52 |
| F>E / common | 96 | 0 | 0 | 0 | 0 |
| F>E / common-uniform | 96 | 0 | 0 | 0 | 0 |
| D>Es>F>Es / frozen | 96 | 0 | 0 | 0 | 51 |
| D>Es>F>Es / native | 96 | 0 | 0 | 0 | 51 |
| D>Es>F>Es / common | 96 | 0 | 0 | 0 | 0 |
| D>Es>F>Es / common-uniform | 96 | 0 | 0 | 0 | 0 |

## Metrics (mean over scenes, 95 % CI)

### detail gain, fine (s1) — better: higher

| Order | Mean [95 % CI] | Δ vs F [95 % CI] | Scenes |
|---|---|---|---|
| F | 1 [1, 1] | +0 [+0, +0] | 32 |
| E>F / frozen | 1.309 [1.298, 1.321] | +0.3092 [+0.2981, +0.3215] | 32 |
| E>F / native | 1.309 [1.297, 1.321] | +0.3087 [+0.2976, +0.3207] | 32 |
| E>F / common | 1.308 [1.297, 1.32] | +0.3084 [+0.2974, +0.3206] | 32 |
| E>F / common-uniform | 1.308 [1.298, 1.321] | +0.3084 [+0.2976, +0.3207] | 32 |
| F>E / frozen | 1.414 [1.399, 1.431] | +0.4144 [+0.399, +0.4307] | 32 |
| F>E / native | 1.414 [1.399, 1.431] | +0.4144 [+0.3999, +0.4307] | 32 |
| F>E / common | 1.412 [1.397, 1.429] | +0.4123 [+0.3974, +0.4287] | 32 |
| F>E / common-uniform | 1.451 [1.355, 1.523] | +0.4513 [+0.3563, +0.5239] | 32 |
| D>Es>F>Es / frozen | 1.34 [1.326, 1.354] | +0.3398 [+0.3269, +0.3541] | 32 |
| D>Es>F>Es / native | 1.34 [1.327, 1.354] | +0.3396 [+0.3266, +0.354] | 32 |
| D>Es>F>Es / common | 1.339 [1.325, 1.353] | +0.3385 [+0.3259, +0.3529] | 32 |
| D>Es>F>Es / common-uniform | 1.365 [1.284, 1.42] | +0.3649 [+0.2814, +0.4198] | 32 |

### detail gain (s2) — better: higher

| Order | Mean [95 % CI] | Δ vs F [95 % CI] | Scenes |
|---|---|---|---|
| F | 1 [1, 1] | +0 [+0, +0] | 32 |
| E>F / frozen | 1.293 [1.269, 1.317] | +0.2933 [+0.2679, +0.317] | 32 |
| E>F / native | 1.293 [1.268, 1.317] | +0.2929 [+0.2677, +0.3167] | 32 |
| E>F / common | 1.293 [1.268, 1.317] | +0.2926 [+0.2671, +0.3166] | 32 |
| E>F / common-uniform | 1.293 [1.268, 1.316] | +0.2926 [+0.2672, +0.3163] | 32 |
| F>E / frozen | 1.346 [1.315, 1.377] | +0.3463 [+0.315, +0.3766] | 32 |
| F>E / native | 1.346 [1.315, 1.377] | +0.3463 [+0.3148, +0.3776] | 32 |
| F>E / common | 1.345 [1.313, 1.376] | +0.3446 [+0.3126, +0.376] | 32 |
| F>E / common-uniform | 1.428 [1.371, 1.479] | +0.4279 [+0.3715, +0.4806] | 32 |
| D>Es>F>Es / frozen | 1.299 [1.272, 1.326] | +0.299 [+0.2715, +0.3256] | 32 |
| D>Es>F>Es / native | 1.299 [1.271, 1.325] | +0.2988 [+0.2717, +0.3257] | 32 |
| D>Es>F>Es / common | 1.298 [1.271, 1.326] | +0.2979 [+0.2706, +0.3248] | 32 |
| D>Es>F>Es / common-uniform | 1.355 [1.313, 1.392] | +0.3551 [+0.3121, +0.3919] | 32 |

### detail gain, coarse (s4) — better: higher

| Order | Mean [95 % CI] | Δ vs F [95 % CI] | Scenes |
|---|---|---|---|
| F | 1 [1, 1] | +0 [+0, +0] | 32 |
| E>F / frozen | 1.119 [1.099, 1.142] | +0.119 [+0.0991, +0.142] | 32 |
| E>F / native | 1.119 [1.098, 1.142] | +0.1187 [+0.09851, +0.1416] | 32 |
| E>F / common | 1.118 [1.098, 1.142] | +0.1183 [+0.09822, +0.1419] | 32 |
| E>F / common-uniform | 1.118 [1.098, 1.142] | +0.1183 [+0.09826, +0.1412] | 32 |
| F>E / frozen | 1.145 [1.124, 1.168] | +0.1447 [+0.1237, +0.1673] | 32 |
| F>E / native | 1.145 [1.124, 1.167] | +0.1447 [+0.1239, +0.1674] | 32 |
| F>E / common | 1.143 [1.122, 1.167] | +0.1434 [+0.1221, +0.1664] | 32 |
| F>E / common-uniform | 1.214 [1.184, 1.247] | +0.2144 [+0.1832, +0.2472] | 32 |
| D>Es>F>Es / frozen | 1.121 [1.102, 1.143] | +0.1215 [+0.1022, +0.1433] | 32 |
| D>Es>F>Es / native | 1.121 [1.103, 1.143] | +0.1213 [+0.1019, +0.142] | 32 |
| D>Es>F>Es / common | 1.121 [1.101, 1.142] | +0.1206 [+0.1014, +0.1422] | 32 |
| D>Es>F>Es / common-uniform | 1.161 [1.14, 1.184] | +0.1612 [+0.1399, +0.1843] | 32 |

### detail orthogonal energy (s2) — better: lower

| Order | Mean [95 % CI] | Δ vs F [95 % CI] | Scenes |
|---|---|---|---|
| F | 0 [0, 0] | +0 [+0, +0] | 32 |
| E>F / frozen | 0.03448 [0.03044, 0.03853] | +0.03448 [+0.03042, +0.0384] | 32 |
| E>F / native | 0.03442 [0.03033, 0.03841] | +0.03442 [+0.03035, +0.0384] | 32 |
| E>F / common | 0.03439 [0.03035, 0.03821] | +0.03439 [+0.03032, +0.03838] | 32 |
| E>F / common-uniform | 0.03439 [0.03037, 0.03827] | +0.03439 [+0.0303, +0.03825] | 32 |
| F>E / frozen | 0.03403 [0.02964, 0.03837] | +0.03403 [+0.02977, +0.0385] | 32 |
| F>E / native | 0.03403 [0.02972, 0.03849] | +0.03403 [+0.02974, +0.03836] | 32 |
| F>E / common | 0.03394 [0.02965, 0.03829] | +0.03394 [+0.02964, +0.03824] | 32 |
| F>E / common-uniform | 0.1785 [0.1035, 0.271] | +0.1785 [+0.1028, +0.2708] | 32 |
| D>Es>F>Es / frozen | 0.0284 [0.025, 0.03187] | +0.0284 [+0.02506, +0.03183] | 32 |
| D>Es>F>Es / native | 0.02837 [0.02499, 0.03188] | +0.02837 [+0.02489, +0.03174] | 32 |
| D>Es>F>Es / common | 0.02831 [0.02489, 0.03163] | +0.02831 [+0.02491, +0.03177] | 32 |
| D>Es>F>Es / common-uniform | 0.09175 [0.05632, 0.1373] | +0.09175 [+0.05631, +0.1381] | 32 |

### detail gain s2, shadows — better: higher

| Order | Mean [95 % CI] | Δ vs F [95 % CI] | Scenes |
|---|---|---|---|
| F | 1 [1, 1] | +0 [+0, +0] | 29 |
| E>F / frozen | 1.299 [1.273, 1.323] | +0.2995 [+0.2722, +0.3225] | 29 |
| E>F / native | 1.299 [1.272, 1.323] | +0.2995 [+0.2718, +0.3223] | 29 |
| E>F / common | 1.299 [1.272, 1.323] | +0.2995 [+0.2726, +0.3226] | 29 |
| E>F / common-uniform | 1.299 [1.272, 1.322] | +0.2995 [+0.2713, +0.322] | 29 |
| F>E / frozen | 1.309 [1.277, 1.335] | +0.3087 [+0.2766, +0.3353] | 29 |
| F>E / native | 1.309 [1.277, 1.335] | +0.3087 [+0.2771, +0.3354] | 29 |
| F>E / common | 1.307 [1.275, 1.334] | +0.3067 [+0.2743, +0.3335] | 29 |
| F>E / common-uniform | 1.457 [1.381, 1.534] | +0.4569 [+0.3799, +0.534] | 29 |
| D>Es>F>Es / frozen | 1.281 [1.253, 1.305] | +0.281 [+0.2534, +0.3048] | 29 |
| D>Es>F>Es / native | 1.281 [1.253, 1.304] | +0.281 [+0.2535, +0.3047] | 29 |
| D>Es>F>Es / common | 1.28 [1.252, 1.304] | +0.2801 [+0.2523, +0.3037] | 29 |
| D>Es>F>Es / common-uniform | 1.383 [1.333, 1.432] | +0.3827 [+0.3325, +0.4314] | 29 |

### detail gain s2, midtones — better: higher

| Order | Mean [95 % CI] | Δ vs F [95 % CI] | Scenes |
|---|---|---|---|
| F | 1 [1, 1] | +0 [+0, +0] | 32 |
| E>F / frozen | 1.259 [1.238, 1.282] | +0.2591 [+0.2381, +0.2825] | 32 |
| E>F / native | 1.258 [1.238, 1.282] | +0.2583 [+0.2373, +0.2817] | 32 |
| E>F / common | 1.258 [1.237, 1.281] | +0.2578 [+0.2364, +0.2808] | 32 |
| E>F / common-uniform | 1.258 [1.237, 1.281] | +0.2578 [+0.2367, +0.281] | 32 |
| F>E / frozen | 1.385 [1.363, 1.409] | +0.3848 [+0.3632, +0.4082] | 32 |
| F>E / native | 1.385 [1.364, 1.409] | +0.3848 [+0.3637, +0.4083] | 32 |
| F>E / common | 1.384 [1.362, 1.407] | +0.3837 [+0.3625, +0.4072] | 32 |
| F>E / common-uniform | 1.408 [1.387, 1.432] | +0.4082 [+0.3866, +0.4313] | 32 |
| D>Es>F>Es / frozen | 1.304 [1.283, 1.327] | +0.304 [+0.2829, +0.3264] | 32 |
| D>Es>F>Es / native | 1.304 [1.283, 1.327] | +0.3036 [+0.2826, +0.3269] | 32 |
| D>Es>F>Es / common | 1.303 [1.282, 1.326] | +0.3029 [+0.2816, +0.3264] | 32 |
| D>Es>F>Es / common-uniform | 1.313 [1.293, 1.335] | +0.3132 [+0.2923, +0.3361] | 32 |

### detail gain s2, highlights — better: higher

| Order | Mean [95 % CI] | Δ vs F [95 % CI] | Scenes |
|---|---|---|---|
| F | 1 [1, 1] | +0 [+0, +0] | 24 |
| E>F / frozen | 1.225 [1.187, 1.266] | +0.2254 [+0.1877, +0.2669] | 24 |
| E>F / native | 1.222 [1.185, 1.263] | +0.2216 [+0.1834, +0.2619] | 24 |
| E>F / common | 1.216 [1.178, 1.258] | +0.2157 [+0.1777, +0.2564] | 24 |
| E>F / common-uniform | 1.216 [1.178, 1.256] | +0.2157 [+0.178, +0.2565] | 24 |
| F>E / frozen | 1.295 [1.248, 1.342] | +0.2945 [+0.2479, +0.3416] | 24 |
| F>E / native | 1.295 [1.248, 1.342] | +0.2945 [+0.247, +0.3408] | 24 |
| F>E / common | 1.294 [1.247, 1.341] | +0.2938 [+0.247, +0.3402] | 24 |
| F>E / common-uniform | 1.301 [1.255, 1.349] | +0.3014 [+0.2542, +0.349] | 24 |
| D>Es>F>Es / frozen | 1.25 [1.209, 1.294] | +0.2505 [+0.2089, +0.2942] | 24 |
| D>Es>F>Es / native | 1.249 [1.208, 1.293] | +0.2488 [+0.2086, +0.2919] | 24 |
| D>Es>F>Es / common | 1.246 [1.205, 1.289] | +0.246 [+0.2047, +0.29] | 24 |
| D>Es>F>Es / common-uniform | 1.25 [1.208, 1.292] | +0.2496 [+0.2079, +0.2942] | 24 |

### contour steps per 1000 flat px — better: lower

| Order | Mean [95 % CI] | Δ vs F [95 % CI] | Scenes |
|---|---|---|---|
| F | 8.629 [3.273, 14.26] | +0 [+0, +0] | 12 |
| E>F / frozen | 8.629 [3.333, 14.17] | +0 [+0, +0] | 12 |
| E>F / native | 8.629 [3.273, 14.26] | +0 [+0, +0] | 12 |
| E>F / common | 8.629 [3.273, 14.36] | +0 [+0, +0] | 12 |
| E>F / common-uniform | 8.629 [3.273, 14.29] | +0 [+0, +0] | 12 |
| F>E / frozen | 7.608 [2.606, 12.96] | -1.02 [-2.946, +0] | 12 |
| F>E / native | 7.608 [2.572, 13.24] | -1.02 [-2.946, +0] | 12 |
| F>E / common | 7.608 [2.606, 13.31] | -1.02 [-2.946, +0] | 12 |
| F>E / common-uniform | 7.379 [2.478, 12.43] | -1.249 [-3.185, +0] | 12 |
| D>Es>F>Es / frozen | 7.608 [2.572, 12.96] | -1.02 [-2.832, +0] | 12 |
| D>Es>F>Es / native | 7.608 [2.572, 13.02] | -1.02 [-2.832, +0] | 12 |
| D>Es>F>Es / common | 7.608 [2.572, 12.93] | -1.02 [-2.832, +0] | 12 |
| D>Es>F>Es / common-uniform | 7.723 [2.606, 13.21] | -0.9058 [-2.717, +0] | 12 |

### flat step p99 (PQ codes) — better: lower

| Order | Mean [95 % CI] | Δ vs F [95 % CI] | Scenes |
|---|---|---|---|
| F | 5.26 [3.987, 6.596] | +0 [+0, +0] | 27 |
| E>F / frozen | 5.438 [4.16, 6.787] | +0.1788 [+0.04377, +0.3811] | 27 |
| E>F / native | 5.432 [4.147, 6.746] | +0.1723 [+0.03805, +0.3728] | 27 |
| E>F / common | 5.421 [4.138, 6.792] | +0.1612 [+0.03095, +0.3564] | 27 |
| E>F / common-uniform | 5.421 [4.131, 6.743] | +0.1612 [+0.03019, +0.3543] | 27 |
| F>E / frozen | 7.103 [5.294, 8.98] | +1.843 [+1.235, +2.485] | 27 |
| F>E / native | 7.103 [5.318, 8.932] | +1.843 [+1.256, +2.478] | 27 |
| F>E / common | 7.09 [5.297, 8.994] | +1.831 [+1.241, +2.465] | 27 |
| F>E / common-uniform | 6.572 [4.849, 8.411] | +1.313 [+0.2947, +2.329] | 27 |
| D>Es>F>Es / frozen | 6.083 [4.586, 7.653] | +0.8234 [+0.5383, +1.131] | 27 |
| D>Es>F>Es / native | 6.081 [4.624, 7.644] | +0.8212 [+0.5402, +1.125] | 27 |
| D>Es>F>Es / common | 6.072 [4.565, 7.655] | +0.812 [+0.5271, +1.114] | 27 |
| D>Es>F>Es / common-uniform | 6.578 [4.713, 8.533] | +1.319 [+0.06923, +2.735] | 27 |

### flat noise (PQ codes) — better: lower

| Order | Mean [95 % CI] | Δ vs F [95 % CI] | Scenes |
|---|---|---|---|
| F | n/a | n/a | 0 |
| E>F / frozen | n/a | n/a | 0 |
| E>F / native | n/a | n/a | 0 |
| E>F / common | n/a | n/a | 0 |
| E>F / common-uniform | n/a | n/a | 0 |
| F>E / frozen | n/a | n/a | 0 |
| F>E / native | n/a | n/a | 0 |
| F>E / common | n/a | n/a | 0 |
| F>E / common-uniform | n/a | n/a | 0 |
| D>Es>F>Es / frozen | n/a | n/a | 0 |
| D>Es>F>Es / native | n/a | n/a | 0 |
| D>Es>F>Es / common | n/a | n/a | 0 |
| D>Es>F>Es / common-uniform | n/a | n/a | 0 |

### halo overshoot p99 (PQ codes) — better: lower

| Order | Mean [95 % CI] | Δ vs F [95 % CI] | Scenes |
|---|---|---|---|
| F | 0 [0, 0] | +0 [+0, +0] | 32 |
| E>F / frozen | 8.894 [7.894, 9.932] | +8.894 [+7.905, +9.95] | 32 |
| E>F / native | 8.853 [7.839, 9.894] | +8.853 [+7.859, +9.877] | 32 |
| E>F / common | 8.82 [7.816, 9.845] | +8.82 [+7.837, +9.827] | 32 |
| E>F / common-uniform | 8.82 [7.808, 9.843] | +8.82 [+7.829, +9.857] | 32 |
| F>E / frozen | 12.71 [11.52, 13.74] | +12.71 [+11.54, +13.72] | 32 |
| F>E / native | 12.71 [11.52, 13.72] | +12.71 [+11.53, +13.71] | 32 |
| F>E / common | 12.6 [11.45, 13.63] | +12.6 [+11.45, +13.63] | 32 |
| F>E / common-uniform | 36.84 [26.22, 48.62] | +36.84 [+26.07, +48.73] | 32 |
| D>Es>F>Es / frozen | 9.281 [8.328, 10.16] | +9.281 [+8.36, +10.17] | 32 |
| D>Es>F>Es / native | 9.26 [8.312, 10.12] | +9.26 [+8.322, +10.12] | 32 |
| D>Es>F>Es / common | 9.194 [8.266, 10.07] | +9.194 [+8.265, +10.07] | 32 |
| D>Es>F>Es / common-uniform | 22.23 [15.9, 29.46] | +22.23 [+15.87, +29.41] | 32 |

### halo overshoot max (PQ codes) — better: lower

| Order | Mean [95 % CI] | Δ vs F [95 % CI] | Scenes |
|---|---|---|---|
| F | 0 [0, 0] | +0 [+0, +0] | 32 |
| E>F / frozen | 56.1 [51.18, 60.45] | +56.1 [+51.1, +60.4] | 32 |
| E>F / native | 56.1 [51.3, 60.42] | +56.1 [+51.12, +60.39] | 32 |
| E>F / common | 56.1 [51.16, 60.48] | +56.1 [+51.23, +60.4] | 32 |
| E>F / common-uniform | 56.1 [51.16, 60.41] | +56.1 [+51.07, +60.45] | 32 |
| F>E / frozen | 49.11 [47.37, 50.85] | +49.11 [+47.38, +50.9] | 32 |
| F>E / native | 49.11 [47.34, 50.83] | +49.11 [+47.34, +50.82] | 32 |
| F>E / common | 49.18 [47.27, 51.07] | +49.18 [+47.24, +51.05] | 32 |
| F>E / common-uniform | 88.52 [71.31, 107.1] | +88.52 [+71.16, +106.9] | 32 |
| D>Es>F>Es / frozen | 43.86 [41.18, 46.22] | +43.86 [+41.18, +46.21] | 32 |
| D>Es>F>Es / native | 43.85 [41.14, 46.18] | +43.85 [+41.12, +46.21] | 32 |
| D>Es>F>Es / common | 43.88 [41.09, 46.23] | +43.88 [+41.16, +46.24] | 32 |
| D>Es>F>Es / common-uniform | 72.5 [59.13, 86.73] | +72.5 [+59.05, +86.26] | 32 |

### drift, frame mean (nits) — better: zero

| Order | Mean [95 % CI] | Δ vs F [95 % CI] | Scenes |
|---|---|---|---|
| F | 0 [0, 0] | +0 [+0, +0] | 32 |
| E>F / frozen | 0.1489 [0.1142, 0.1868] | +0.1489 [+0.1133, +0.1874] | 32 |
| E>F / native | 0.107 [0.08396, 0.1313] | +0.107 [+0.08416, +0.1315] | 32 |
| E>F / common | 0.06165 [0.03499, 0.09209] | +0.06165 [+0.03443, +0.09191] | 32 |
| E>F / common-uniform | 0.06165 [0.03465, 0.09212] | +0.06165 [+0.03434, +0.09164] | 32 |
| F>E / frozen | 0.3975 [0.3104, 0.4928] | +0.3975 [+0.3103, +0.494] | 32 |
| F>E / native | 0.3975 [0.3087, 0.495] | +0.3975 [+0.3112, +0.4932] | 32 |
| F>E / common | 0.1447 [0.07863, 0.2231] | +0.1447 [+0.0787, +0.2212] | 32 |
| F>E / common-uniform | 0.1447 [0.07823, 0.2249] | +0.1447 [+0.07716, +0.2191] | 32 |
| D>Es>F>Es / frozen | 0.2439 [0.1897, 0.3035] | +0.2439 [+0.19, +0.3033] | 32 |
| D>Es>F>Es / native | 0.2257 [0.179, 0.2747] | +0.2257 [+0.178, +0.2765] | 32 |
| D>Es>F>Es / common | 0.09187 [0.04996, 0.1372] | +0.09187 [+0.05017, +0.1382] | 32 |
| D>Es>F>Es / common-uniform | 0.09187 [0.05072, 0.1384] | +0.09187 [+0.04992, +0.1391] | 32 |

### drift, low-pass MAD (nits) — better: lower

| Order | Mean [95 % CI] | Δ vs F [95 % CI] | Scenes |
|---|---|---|---|
| F | 0 [0, 0] | +0 [+0, +0] | 32 |
| E>F / frozen | 0.1731 [0.1391, 0.2103] | +0.1731 [+0.1394, +0.2097] | 32 |
| E>F / native | 0.1548 [0.1299, 0.1805] | +0.1548 [+0.1295, +0.1795] | 32 |
| E>F / common | 0.1738 [0.1433, 0.2047] | +0.1738 [+0.1442, +0.2042] | 32 |
| E>F / common-uniform | 0.1738 [0.1441, 0.2036] | +0.1738 [+0.1439, +0.2044] | 32 |
| F>E / frozen | 0.4159 [0.3274, 0.5104] | +0.4159 [+0.3282, +0.5086] | 32 |
| F>E / native | 0.4159 [0.3279, 0.5123] | +0.4159 [+0.3267, +0.5107] | 32 |
| F>E / common | 0.3417 [0.2787, 0.4101] | +0.3417 [+0.2772, +0.4103] | 32 |
| F>E / common-uniform | 0.3865 [0.3035, 0.4904] | +0.3865 [+0.3006, +0.4913] | 32 |
| D>Es>F>Es / frozen | 0.2601 [0.2061, 0.3164] | +0.2601 [+0.2066, +0.3182] | 32 |
| D>Es>F>Es / native | 0.2452 [0.1983, 0.2936] | +0.2452 [+0.1977, +0.2951] | 32 |
| D>Es>F>Es / common | 0.2172 [0.181, 0.2561] | +0.2172 [+0.1799, +0.256] | 32 |
| D>Es>F>Es / common-uniform | 0.22 [0.1778, 0.2684] | +0.22 [+0.1777, +0.2681] | 32 |

### brightness budget use (1 = limit) — better: lower

| Order | Mean [95 % CI] | Δ vs F [95 % CI] | Scenes |
|---|---|---|---|
| F | 0.7275 [0.6087, 0.8379] | +0 [+0, +0] | 32 |
| E>F / frozen | 0.8026 [0.6943, 0.9029] | +0.07514 [+0.05524, +0.09722] | 32 |
| E>F / native | 0.7909 [0.6885, 0.8848] | +0.0634 [+0.04389, +0.08619] | 32 |
| E>F / common | 0.7771 [0.6787, 0.8675] | +0.04957 [+0.02765, +0.07454] | 32 |
| E>F / common-uniform | 0.7771 [0.6785, 0.869] | +0.04957 [+0.02733, +0.07412] | 32 |
| F>E / frozen | 0.9184 [0.8177, 1.018] | +0.1909 [+0.149, +0.2356] | 32 |
| F>E / native | 0.9184 [0.8153, 1.015] | +0.1909 [+0.1488, +0.2366] | 32 |
| F>E / common | 0.8367 [0.7613, 0.9071] | +0.1092 [+0.06123, +0.1612] | 32 |
| F>E / common-uniform | 0.8367 [0.7604, 0.9058] | +0.1092 [+0.06151, +0.161] | 32 |
| D>Es>F>Es / frozen | 0.8452 [0.7399, 0.9449] | +0.1177 [+0.09053, +0.147] | 32 |
| D>Es>F>Es / native | 0.84 [0.7343, 0.9365] | +0.1125 [+0.08576, +0.1416] | 32 |
| D>Es>F>Es / common | 0.7979 [0.7078, 0.8825] | +0.07037 [+0.04013, +0.1044] | 32 |
| D>Es>F>Es / common-uniform | 0.7979 [0.7087, 0.8832] | +0.07037 [+0.03988, +0.1047] | 32 |

### max channel (nits) — better: lower

| Order | Mean [95 % CI] | Δ vs F [95 % CI] | Scenes |
|---|---|---|---|
| F | 476.5 [417.8, 535.8] | +0 [+0, +0] | 32 |
| E>F / frozen | 488.9 [428.8, 550.7] | +12.39 [+5.498, +20.86] | 32 |
| E>F / native | 485.8 [424.7, 546] | +9.321 [+1.479, +18.39] | 32 |
| E>F / common | 482.7 [422.4, 542.9] | +6.199 [-3.211, +16.37] | 32 |
| E>F / common-uniform | 482.7 [421.9, 542.3] | +6.199 [-3.61, +16.39] | 32 |
| F>E / frozen | 601.4 [530.7, 675] | +124.9 [+101.7, +149.6] | 32 |
| F>E / native | 601.4 [531, 673.5] | +124.9 [+100.8, +149.7] | 32 |
| F>E / common | 597.1 [525.2, 669.4] | +120.7 [+98.19, +145.3] | 32 |
| F>E / common-uniform | 601 [529.4, 672.3] | +124.5 [+101.1, +149.5] | 32 |
| D>Es>F>Es / frozen | 533.4 [468.4, 596.6] | +56.96 [+46, +69.07] | 32 |
| D>Es>F>Es / native | 531.8 [468.4, 596.3] | +55.36 [+44.55, +67.46] | 32 |
| D>Es>F>Es / common | 528.6 [465.1, 592.1] | +52.16 [+41.64, +64.16] | 32 |
| D>Es>F>Es / common-uniform | 530 [466.4, 593.2] | +53.54 [+42.71, +65.64] | 32 |

### chroma ratio, median — better: one

| Order | Mean [95 % CI] | Δ vs F [95 % CI] | Scenes |
|---|---|---|---|
| F | 1 [1, 1] | +0 [+0, +0] | 32 |
| E>F / frozen | 1 [1, 1] | +0 [+0, +0] | 32 |
| E>F / native | 1 [1, 1] | +8.327e-17 [+0, +2.498e-16] | 32 |
| E>F / common | 1 [1, 1] | +8.327e-17 [+0, +2.498e-16] | 32 |
| E>F / common-uniform | 1 [1, 1] | +8.327e-17 [+0, +2.498e-16] | 32 |
| F>E / frozen | 1 [1, 1] | +0 [+0, +0] | 32 |
| F>E / native | 1 [1, 1] | +0 [+0, +0] | 32 |
| F>E / common | 1 [1, 1] | +0 [+0, +0] | 32 |
| F>E / common-uniform | 1 [1, 1] | +0 [+0, +0] | 32 |
| D>Es>F>Es / frozen | 1 [1, 1] | +0 [+0, +0] | 32 |
| D>Es>F>Es / native | 1 [1, 1] | +5.551e-17 [+0, +1.665e-16] | 32 |
| D>Es>F>Es / common | 1 [1, 1] | +6.245e-17 [+0, +1.874e-16] | 32 |
| D>Es>F>Es / common-uniform | 1 [1, 1] | +5.551e-17 [+0, +1.665e-16] | 32 |

### chroma ratio, 5th percentile — better: one

| Order | Mean [95 % CI] | Δ vs F [95 % CI] | Scenes |
|---|---|---|---|
| F | 1 [1, 1] | +0 [+0, +0] | 32 |
| E>F / frozen | 1 [1, 1] | -4.646e-11 [-1.394e-10, -4.479e-15] | 32 |
| E>F / native | 1 [1, 1] | -4.617e-11 [-1.385e-10, -4.677e-15] | 32 |
| E>F / common | 1 [1, 1] | -4.597e-11 [-1.379e-10, -4.625e-15] | 32 |
| E>F / common-uniform | 1 [1, 1] | -4.597e-11 [-1.379e-10, -4.632e-15] | 32 |
| F>E / frozen | 1 [1, 1] | -3.074e-15 [-3.58e-15, -2.588e-15] | 32 |
| F>E / native | 1 [1, 1] | -3.074e-15 [-3.581e-15, -2.581e-15] | 32 |
| F>E / common | 1 [1, 1] | -3.081e-15 [-3.591e-15, -2.588e-15] | 32 |
| F>E / common-uniform | 1 [1, 1] | -3.091e-15 [-3.615e-15, -2.599e-15] | 32 |
| D>Es>F>Es / frozen | 1 [1, 1] | -1.851e-11 [-5.553e-11, -4.299e-15] | 32 |
| D>Es>F>Es / native | 1 [1, 1] | -1.841e-11 [-5.523e-11, -4.236e-15] | 32 |
| D>Es>F>Es / common | 1 [1, 1] | -1.834e-11 [-5.501e-11, -4.226e-15] | 32 |
| D>Es>F>Es / common-uniform | 1 [1, 1] | -1.834e-11 [-5.501e-11, -4.219e-15] | 32 |

### hue deviation p95 (deg) — better: lower

| Order | Mean [95 % CI] | Δ vs F [95 % CI] | Scenes |
|---|---|---|---|
| F | 0 [0, 0] | +0 [+0, +0] | 32 |
| E>F / frozen | 2.043e-13 [1.75e-13, 2.357e-13] | +2.043e-13 [+1.753e-13, +2.351e-13] | 32 |
| E>F / native | 2.238e-13 [1.877e-13, 2.623e-13] | +2.238e-13 [+1.883e-13, +2.611e-13] | 32 |
| E>F / common | 2.244e-13 [1.883e-13, 2.632e-13] | +2.244e-13 [+1.883e-13, +2.626e-13] | 32 |
| E>F / common-uniform | 2.244e-13 [1.886e-13, 2.638e-13] | +2.244e-13 [+1.889e-13, +2.626e-13] | 32 |
| F>E / frozen | 2.111e-13 [1.767e-13, 2.475e-13] | +2.111e-13 [+1.767e-13, +2.475e-13] | 32 |
| F>E / native | 2.111e-13 [1.762e-13, 2.481e-13] | +2.111e-13 [+1.762e-13, +2.481e-13] | 32 |
| F>E / common | 2.123e-13 [1.77e-13, 2.493e-13] | +2.123e-13 [+1.765e-13, +2.493e-13] | 32 |
| F>E / common-uniform | 2.126e-13 [1.776e-13, 2.499e-13] | +2.126e-13 [+1.776e-13, +2.505e-13] | 32 |
| D>Es>F>Es / frozen | 2.36e-13 [1.995e-13, 2.744e-13] | +2.36e-13 [+2.007e-13, +2.733e-13] | 32 |
| D>Es>F>Es / native | 2.371e-13 [2.007e-13, 2.756e-13] | +2.371e-13 [+1.998e-13, +2.75e-13] | 32 |
| D>Es>F>Es / common | 2.383e-13 [2.013e-13, 2.777e-13] | +2.383e-13 [+2.013e-13, +2.765e-13] | 32 |
| D>Es>F>Es / common-uniform | 2.386e-13 [2.01e-13, 2.768e-13] | +2.386e-13 [+2.022e-13, +2.774e-13] | 32 |

### flicker, mean (PQ codes) — better: lower

| Order | Mean [95 % CI] | Δ vs F [95 % CI] | Scenes |
|---|---|---|---|
| F | 0 [0, 0] | +0 [+0, +0] | 32 |
| E>F / frozen | 2.07 [1.799, 2.37] | +2.07 [+1.805, +2.373] | 32 |
| E>F / native | 2.068 [1.798, 2.37] | +2.068 [+1.797, +2.365] | 32 |
| E>F / common | 2.067 [1.801, 2.365] | +2.067 [+1.795, +2.368] | 32 |
| E>F / common-uniform | 2.067 [1.792, 2.37] | +2.067 [+1.795, +2.363] | 32 |
| F>E / frozen | 3.12 [2.781, 3.462] | +3.12 [+2.775, +3.473] | 32 |
| F>E / native | 3.12 [2.777, 3.461] | +3.12 [+2.78, +3.469] | 32 |
| F>E / common | 3.109 [2.764, 3.46] | +3.109 [+2.765, +3.459] | 32 |
| F>E / common-uniform | 4.359 [3.72, 5.151] | +4.359 [+3.709, +5.123] | 32 |
| D>Es>F>Es / frozen | 2.403 [2.132, 2.689] | +2.403 [+2.139, +2.698] | 32 |
| D>Es>F>Es / native | 2.401 [2.127, 2.694] | +2.401 [+2.133, +2.692] | 32 |
| D>Es>F>Es / common | 2.395 [2.126, 2.688] | +2.395 [+2.123, +2.685] | 32 |
| D>Es>F>Es / common-uniform | 3.25 [2.786, 3.828] | +3.25 [+2.802, +3.807] | 32 |

### flicker, p95 (PQ codes) — better: lower

| Order | Mean [95 % CI] | Δ vs F [95 % CI] | Scenes |
|---|---|---|---|
| F | 0 [0, 0] | +0 [+0, +0] | 32 |
| E>F / frozen | 7.674 [6.714, 8.637] | +7.674 [+6.722, +8.627] | 32 |
| E>F / native | 7.67 [6.716, 8.647] | +7.67 [+6.678, +8.649] | 32 |
| E>F / common | 7.666 [6.703, 8.64] | +7.666 [+6.701, +8.631] | 32 |
| E>F / common-uniform | 7.666 [6.705, 8.641] | +7.666 [+6.686, +8.623] | 32 |
| F>E / frozen | 9.007 [8.123, 9.909] | +9.007 [+8.144, +9.917] | 32 |
| F>E / native | 9.007 [8.143, 9.903] | +9.007 [+8.146, +9.878] | 32 |
| F>E / common | 8.962 [8.102, 9.841] | +8.962 [+8.1, +9.864] | 32 |
| F>E / common-uniform | 14.48 [11.73, 17.88] | +14.48 [+11.68, +17.91] | 32 |
| D>Es>F>Es / frozen | 7.543 [6.761, 8.371] | +7.543 [+6.731, +8.345] | 32 |
| D>Es>F>Es / native | 7.541 [6.737, 8.363] | +7.541 [+6.75, +8.378] | 32 |
| D>Es>F>Es / common | 7.522 [6.728, 8.341] | +7.522 [+6.741, +8.355] | 32 |
| D>Es>F>Es / common-uniform | 11.31 [9.291, 13.97] | +11.31 [+9.27, +14] | 32 |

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
| E>F / frozen | halo_overshoot_max | STICK - SEASON 2 (2026) - Trailer [4K Ul, 27 | 73.7 |
| E>F / frozen | halo_overshoot_max | STICK - SEASON 2 (2026) - Trailer [4K Ul, 3 | 70.9 |
| E>F / frozen | contour_density | STICK - SEASON 2 (2026) - Trailer [4K Ul, 19 | 22.5 |
| E>F / frozen | contour_density | STICK - SEASON 2 (2026) - Trailer [4K Ul, 41 | 21.7 |
| E>F / frozen | flicker_mean | STICK - SEASON 2 (2026) - Trailer [4K Ul, 27 | 5.12 |
| E>F / frozen | flicker_mean | STICK - SEASON 2 (2026) - Trailer [4K Ul, 16 | 3.04 |
| E>F / native | halo_overshoot_max | STICK - SEASON 2 (2026) - Trailer [4K Ul, 27 | 73.7 |
| E>F / native | halo_overshoot_max | STICK - SEASON 2 (2026) - Trailer [4K Ul, 3 | 70.9 |
| E>F / native | contour_density | STICK - SEASON 2 (2026) - Trailer [4K Ul, 19 | 22.5 |
| E>F / native | contour_density | STICK - SEASON 2 (2026) - Trailer [4K Ul, 41 | 21.7 |
| E>F / native | flicker_mean | STICK - SEASON 2 (2026) - Trailer [4K Ul, 27 | 5.12 |
| E>F / native | flicker_mean | STICK - SEASON 2 (2026) - Trailer [4K Ul, 16 | 3.04 |
| E>F / common | halo_overshoot_max | STICK - SEASON 2 (2026) - Trailer [4K Ul, 27 | 73.7 |
| E>F / common | halo_overshoot_max | STICK - SEASON 2 (2026) - Trailer [4K Ul, 3 | 70.9 |
| E>F / common | contour_density | STICK - SEASON 2 (2026) - Trailer [4K Ul, 19 | 22.5 |
| E>F / common | contour_density | STICK - SEASON 2 (2026) - Trailer [4K Ul, 41 | 21.7 |
| E>F / common | flicker_mean | STICK - SEASON 2 (2026) - Trailer [4K Ul, 27 | 5.12 |
| E>F / common | flicker_mean | STICK - SEASON 2 (2026) - Trailer [4K Ul, 16 | 3.04 |
| E>F / common-uniform | halo_overshoot_max | STICK - SEASON 2 (2026) - Trailer [4K Ul, 27 | 73.7 |
| E>F / common-uniform | halo_overshoot_max | STICK - SEASON 2 (2026) - Trailer [4K Ul, 3 | 70.9 |
| E>F / common-uniform | contour_density | STICK - SEASON 2 (2026) - Trailer [4K Ul, 19 | 22.5 |
| E>F / common-uniform | contour_density | STICK - SEASON 2 (2026) - Trailer [4K Ul, 41 | 21.7 |
| E>F / common-uniform | flicker_mean | STICK - SEASON 2 (2026) - Trailer [4K Ul, 27 | 5.12 |
| E>F / common-uniform | flicker_mean | STICK - SEASON 2 (2026) - Trailer [4K Ul, 16 | 3.04 |
| F>E / frozen | halo_overshoot_max | STICK - SEASON 2 (2026) - Trailer [4K Ul, 45 | 60.2 |
| F>E / frozen | halo_overshoot_max | STICK - SEASON 2 (2026) - Trailer [4K Ul, 27 | 57.5 |
| F>E / frozen | contour_density | STICK - SEASON 2 (2026) - Trailer [4K Ul, 19 | 21.2 |
| F>E / frozen | contour_density | STICK - SEASON 2 (2026) - Trailer [4K Ul, 47 | 20.4 |
| F>E / frozen | flicker_mean | STICK - SEASON 2 (2026) - Trailer [4K Ul, 27 | 5.84 |
| F>E / frozen | flicker_mean | STICK - SEASON 2 (2026) - Trailer [4K Ul, 16 | 4.91 |
| F>E / native | halo_overshoot_max | STICK - SEASON 2 (2026) - Trailer [4K Ul, 45 | 60.2 |
| F>E / native | halo_overshoot_max | STICK - SEASON 2 (2026) - Trailer [4K Ul, 27 | 57.5 |
| F>E / native | contour_density | STICK - SEASON 2 (2026) - Trailer [4K Ul, 19 | 21.2 |
| F>E / native | contour_density | STICK - SEASON 2 (2026) - Trailer [4K Ul, 47 | 20.4 |
| F>E / native | flicker_mean | STICK - SEASON 2 (2026) - Trailer [4K Ul, 27 | 5.84 |
| F>E / native | flicker_mean | STICK - SEASON 2 (2026) - Trailer [4K Ul, 16 | 4.91 |
| F>E / common | halo_overshoot_max | STICK - SEASON 2 (2026) - Trailer [4K Ul, 45 | 61.1 |
| F>E / common | halo_overshoot_max | STICK - SEASON 2 (2026) - Trailer [4K Ul, 22 | 59 |
| F>E / common | contour_density | STICK - SEASON 2 (2026) - Trailer [4K Ul, 19 | 21.2 |
| F>E / common | contour_density | STICK - SEASON 2 (2026) - Trailer [4K Ul, 47 | 20.4 |
| F>E / common | flicker_mean | STICK - SEASON 2 (2026) - Trailer [4K Ul, 27 | 5.84 |
| F>E / common | flicker_mean | STICK - SEASON 2 (2026) - Trailer [4K Ul, 16 | 4.88 |
| F>E / common-uniform | halo_overshoot_max | STICK - SEASON 2 (2026) - Trailer [4K Ul, 22 | 202 |
| F>E / common-uniform | halo_overshoot_max | STICK - SEASON 2 (2026) - Trailer [4K Ul, 3 | 190 |
| F>E / common-uniform | contour_density | STICK - SEASON 2 (2026) - Trailer [4K Ul, 47 | 20.4 |
| F>E / common-uniform | contour_density | STICK - SEASON 2 (2026) - Trailer [4K Ul, 37 | 20 |
| F>E / common-uniform | flicker_mean | STICK - SEASON 2 (2026) - Trailer [4K Ul, 22 | 12.5 |
| F>E / common-uniform | flicker_mean | STICK - SEASON 2 (2026) - Trailer [4K Ul, 16 | 8.07 |
| D>Es>F>Es / frozen | halo_overshoot_max | STICK - SEASON 2 (2026) - Trailer [4K Ul, 38 | 53.4 |
| D>Es>F>Es / frozen | halo_overshoot_max | STICK - SEASON 2 (2026) - Trailer [4K Ul, 27 | 53.2 |
| D>Es>F>Es / frozen | contour_density | STICK - SEASON 2 (2026) - Trailer [4K Ul, 19 | 21.2 |
| D>Es>F>Es / frozen | contour_density | STICK - SEASON 2 (2026) - Trailer [4K Ul, 47 | 20.4 |
| D>Es>F>Es / frozen | flicker_mean | STICK - SEASON 2 (2026) - Trailer [4K Ul, 27 | 5.08 |
| D>Es>F>Es / frozen | flicker_mean | STICK - SEASON 2 (2026) - Trailer [4K Ul, 16 | 3.7 |
| D>Es>F>Es / native | halo_overshoot_max | STICK - SEASON 2 (2026) - Trailer [4K Ul, 38 | 53.4 |
| D>Es>F>Es / native | halo_overshoot_max | STICK - SEASON 2 (2026) - Trailer [4K Ul, 27 | 53.2 |
| D>Es>F>Es / native | contour_density | STICK - SEASON 2 (2026) - Trailer [4K Ul, 19 | 21.2 |
| D>Es>F>Es / native | contour_density | STICK - SEASON 2 (2026) - Trailer [4K Ul, 47 | 20.4 |
| D>Es>F>Es / native | flicker_mean | STICK - SEASON 2 (2026) - Trailer [4K Ul, 27 | 5.08 |
| D>Es>F>Es / native | flicker_mean | STICK - SEASON 2 (2026) - Trailer [4K Ul, 16 | 3.7 |
| D>Es>F>Es / common | halo_overshoot_max | STICK - SEASON 2 (2026) - Trailer [4K Ul, 38 | 53.5 |
| D>Es>F>Es / common | halo_overshoot_max | STICK - SEASON 2 (2026) - Trailer [4K Ul, 27 | 53.2 |
| D>Es>F>Es / common | contour_density | STICK - SEASON 2 (2026) - Trailer [4K Ul, 19 | 21.2 |
| D>Es>F>Es / common | contour_density | STICK - SEASON 2 (2026) - Trailer [4K Ul, 47 | 20.4 |
| D>Es>F>Es / common | flicker_mean | STICK - SEASON 2 (2026) - Trailer [4K Ul, 27 | 5.08 |
| D>Es>F>Es / common | flicker_mean | STICK - SEASON 2 (2026) - Trailer [4K Ul, 16 | 3.68 |
| D>Es>F>Es / common-uniform | halo_overshoot_max | STICK - SEASON 2 (2026) - Trailer [4K Ul, 22 | 158 |
| D>Es>F>Es / common-uniform | halo_overshoot_max | STICK - SEASON 2 (2026) - Trailer [4K Ul, 3 | 147 |
| D>Es>F>Es / common-uniform | contour_density | STICK - SEASON 2 (2026) - Trailer [4K Ul, 19 | 22.5 |
| D>Es>F>Es / common-uniform | contour_density | STICK - SEASON 2 (2026) - Trailer [4K Ul, 47 | 20.4 |
| D>Es>F>Es / common-uniform | flicker_mean | STICK - SEASON 2 (2026) - Trailer [4K Ul, 22 | 9.61 |
| D>Es>F>Es / common-uniform | flicker_mean | STICK - SEASON 2 (2026) - Trailer [4K Ul, 16 | 5.84 |

## CPU time per frame (float64 NumPy reference, seconds)

| Order | D | E_pre | F | E_post | Total |
|---|---|---|---|---|---|
| F | 0.00 | 0.00 | 13.33 | 0.00 | 13.33 |
| E>F / frozen | 0.00 | 2.64 | 13.36 | 0.00 | 16.01 |
| E>F / native | 0.00 | 2.71 | 13.55 | 0.00 | 16.26 |
| E>F / common | 0.00 | 2.71 | 13.46 | 0.00 | 16.58 |
| E>F / common-uniform | 0.00 | 2.72 | 13.53 | 0.00 | 17.28 |
| F>E / frozen | 0.00 | 0.00 | 13.53 | 3.06 | 16.59 |
| F>E / native | 0.00 | 0.00 | 13.64 | 3.04 | 16.68 |
| F>E / common | 0.00 | 0.00 | 13.45 | 3.07 | 17.00 |
| F>E / common-uniform | 0.00 | 0.00 | 13.42 | 3.00 | 19.00 |
| D>Es>F>Es / frozen | 1.47 | 2.62 | 13.30 | 2.98 | 20.37 |
| D>Es>F>Es / native | 1.47 | 2.63 | 13.41 | 2.98 | 20.50 |
| D>Es>F>Es / common | 1.48 | 2.64 | 13.15 | 2.93 | 20.66 |
| D>Es>F>Es / common-uniform | 1.47 | 2.59 | 12.88 | 2.88 | 22.17 |
