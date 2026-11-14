# R1 (Kintsugi, PARKED): degradation dataset + JD4 baseline

Status: parked per user priority change (SD-first). What exists: the dataset
builder, a 60-pair pilot set, and the baseline scorer. The 20k build, full
baseline, and any training are NOT done.

## Clean sources

Train split has 41 sources; quality filter (4K, yuv420p10le) leaves 25,
including dune_part_two (4096 IMAX), oppenheimer, 1917, f1_the_movie,
project_hail_mary and hunger-games trailers. 8-bit 4K train sources
(hexed, nocturne, spider-man_brand_new_day, beekeeper_2, 12_12_12,
cat_in_the_hat) excluded from clean. No bitrate/size fields in inventory-v2;
## Degradations (`tools/state_aware/make_restore_data.py`)

Randomised per pair: 8-bit quant (plain/dithered), hevc_nvenc constqp
(30/34/38, patch-local size), blur (sigma 0.5-1.2), downscale-upscale (x2/x4),
grain remove/add. Aligned 256x256 `.npy` pairs under `G:/state-aware/restore/`
(clean/, degraded/) + manifest.json (seed, title, t, x, y, ops).
Pilot: 60 pairs (seed 7), op mix ~uniform. Bugs fixed during pilot: full-frame
`h` leaked into patch-local downup/hevc sizes (saved 804-row frames); stream
`D>J` order rejected (needs F) so the baseline uses the Python D+J reference.
Resume notes: degradations run per 256-px patch (slow NVENC-per-patch; hevc on
256 px won't reproduce real blocking) — degrade the full frame once, then crop
pairs. `per_src` quota is computed but unused, so early-alphabet titles fill the
cap first — cap per source or shuffle source order with the seed.
## Baseline (`tools/state_aware/baseline_restore.py`)

Python D(floor4)+J reference. Parity caveat: jd4_parity proves the J stage only
as J>F in PQ codes after F+projection, and the full D>J>F chain — NOT the D>J
linear stage alone whose numbers below are the parked baseline. Treat the
reference=native equivalence at D>J-linear as assumed, unverified; on resume,
verify run_dj against native D>J output on a few frames and record max diff
(chain_main and stream_main both require F in the order, so this needs a debug
dump or an F-less test order). Linear-light metrics, medians over 60 pilot pairs:


| metric | degraded (identity) | JD4 out | clean ref |
|---|---|---|---|
| PSNR vs clean (dB) | 69.08 | 67.81 | - |
| blockiness | 0.975 | 0.986 | 0.965 |
| detail energy | 0.00066 | 0.00074 | 0.00068 |

JD4 slightly *lowers* linear PSNR vs identity (detail gain moves pixels) and
nudges blockiness/detail up. The model must beat PSNR 69.08 at equal-or-better
blockiness on the full 20k set. Pilot-only numbers; rerun on 20k when resumed.

## Native-shipping constraint (R2 onwards)

ONNX->Halide supports Relu, Sigmoid, Add, Conv, MaxPool, Reshape, Resize,
Transpose only (src/ir.cpp). Resize is asymmetric/floor with scales only. No
Concat (skips via Add), Mul, Clip, BatchNorm, Gemm; fold norms into Conv;
upsample via that Resize mode. Compile-check every candidate with
halide_onnx_aot (cpu+cuda) before training past imitation. Emitter policy
update: new emitters allowed with 1:1 ORT fixture tests; prefer existing ops
where free; list new ops per candidate. Speed budgets (GTX 1650, 1920 wide):
Kintsugi replaces D+J (~14 ms) at <= 10 ms (small/narrow, reduced-res + full-res
residual; report MACs/px + est. ms); Gaffer <= 1 ms on a coarse grid. No probe
loops at runtime: one forward pass, causal from frame t-1, probing for training
data only.

Names: M-R = Kintsugi, M-G = Gaffer, M-C = Loupe, rule director = SD.
First Loupe point in `G:/state-aware/director/preferences.jsonl`: Barbie 44 s
SD (look 1.15) marginally better than JD4 (1.25), user pick.
