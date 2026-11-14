# SD-net 3: preference fit, v4 relabels, first net, metric hygiene, V-order timing

## (b) First preference model (early Loupe)

`tools/state_aware/sd_preference.py`, fit on `G:/state-aware/director/preferences.jsonl`
(42 rows: 38 used, 4 identical-pair controls excluded — 16 hard picks, 22 soft
ties/weak/no-preference). Features: v4 observer (chroma_ratio, outside_709,
outside_p3, neutralized_fraction, apl_ratio) + YuNet face fraction, plus look,
look², emult and a v4 flag (10 features). Bradley–Terry linear utility, ties as
soft 0.3–0.7 targets.

- LOTO on hard rows: 14/16 at λ=0.3, 13/16 at λ=1.0 and 3.0.
- Baselines on the same 16: majority side 12/16; "prefer the lower look" 6/10
  (only 10 pairs differ in look).
- Fit used λ=1.0; train accuracy 15/16 hard.
- Output: `G:/state-aware/sd-labels-v4/preference.json`.

Honest reading: 16 hard rows across 9 titles is barely data. The model beats
majority-side by 1–2 rows and the fitted weights are extreme (apl_ratio
+47500, neutralized_fraction −105, face_x_chroma −277 — features on very
different scales despite standardisation). It is a labeling prior, not
evidence of a general taste model. More blind picks are the fix, not a bigger
fit.

## (c) Relabel: 220 shots, per-shot look in [1.1, 1.55]

`tools/state_aware/make_sd_labels_v4.py`: same 220 SD2 shots (22 titles × 10,
3 s windows), measured with calib_observe on D>J>V at looks 1.1/1.25/1.5 plus
faces; label = argmax over the 0.05 grid of fitted utility, detail fixed 1.0.
Output: `G:/state-aware/sd-labels-v4/manifest.json` (+ windows/, run.log).

Label distribution (all emult 1.0):
1.1×54, 1.15×11, 1.2×15, 1.25×39, 1.3×48, 1.35×35, 1.4×10, 1.45×2, 1.5×4, 1.55×2.

## (d) SD-net 1: tiny net, trained and AOT-checked

`tools/state_aware/sd_net.py`: NumPy-only (torch still broken in py3.13),
conv3s2/8 → conv3s2/8 → fc4 → 17×30 logit map, look = 1.1+0.45·sigmoid(mean).
1785 params, 400 epochs, seed 20261027. 22 titles → 17 train (510 grids), 5 held
out: dune_part_two, nocturne, the_cat_in_the_hat, ahsoka, project_hail_mary
(150 grids). Output: `G:/state-aware/models/sd_net_v4_1/sd_net.{onnx,npz,json}`
+ fixtures. ONNX uses Conv+Relu only.

- Held-out: MAE 0.089, within-0.05 0.34, exact-grid 0.16 (50 shots).
- Train: MAE 0.077, within-0.05 0.42, exact-grid 0.20 (170 shots).
- Constant-mean baseline on held-out: MAE 0.087, within-0.05 0.34,
  exact-grid 0.24. The net does not beat the constant — honest MISS.
- Per-title held-out MAE: dune 0.117 (pred mean 1.27 vs label 1.19),
  nocturne 0.071, cat_in_hat 0.071, ahsoka 0.065, hail_mary 0.121.
- ONNX Runtime parity: max abs diff 6e-8. AOT compile-check passes for CPU
  and CUDA (`halide_onnx_aot`, cuda capability 75).

SD-net validation vs labels is a grid-regression check, not a visual-quality
claim: beating the constant requires more labels and/or a better target. No
rendered A/B is claimed here.

## Metric hygiene (queued item B)

Two changes, applied to the SD-net validation above and to future reports:

1. Sky hue and gain are reported on the **chromatic core** (the p0-only
   contract: `sky_pastel_weight >= 0.5`) as the contract numbers. The legacy
   full-mask numbers stay as informational columns with v3 alongside, so old
   comparisons keep their meaning. Port-3 evidence (C:/tmp/obs/observe_port3.json):
   chromatic-core gain 1.12 at look 1.25, 1.23–1.24 at 1.5 on all four probe
   frames; core hue p95 4.5–5.5° (Minecraft, HG clips), 2.9–3.1° (Nocturne).
2. Acceptance thresholds scale to the measured native-vs-reference noise
   instead of loose fixed floors. Per-fixture native-vs-maths maxima
   (`G:/state-aware/v4/parity/fixtures.json`), scaled band = 2× max:
   shadow 5.1e-05 → band 1.0e-04 PASS; shadow_bright 4.2e-04 → 8.4e-04
   PASS; sky_pastel 6.2e-04 → 1.2e-03 PASS; near_white 8.7e-05 → 1.7e-04
   PASS. All four fixtures pass their scaled bands (all maxima also sit
   inside the old 6.2e-4 budget). This is the scaled-threshold pass/fail
   applied to the v4 parity fixtures; the SD-net grid-regression check
   itself reports raw MAE/within-0.05/exact-grid with no threshold, so
   there is nothing further to gate there.

- Full GPU-resident D>J>V pipeline (NVDEC → Halide → NVENC, two-point
  8 s − 4 s method, 3 repeats, all V-order records in
  `G:/state-aware/director/gpu-resident/v4-final/benchmark.json`):
  Barbie 1920×960: 32.19 / 32.71 / 33.19 ms/frame (median **32.7**,
  ~31 fps); Nocturne 1920×872: 32.99 / 31.74 / 30.23 ms/frame (median
  **31.7**, ~32 fps). Against the 60 fps budget this is a MISS by ~2×.
  (An earlier 25.5 ms Barbie repeat-0 came from a run whose output was
  superseded by this clean 6-record V-order set; it is excluded, not
  averaged in.) The harness default stays D>J>F; V runs used a temporary
  order patch, reverted afterwards.
- scene_white ≤1 ms: MISS at ~1.5–1.6 ms. Blocker: the five dependent
  full-frame reduction passes stay sequential (mu0→trim0→mu1→trim1
  chain); the histogram win is banked, the remaining ~0.6 ms needs the
  per-pixel transcendental cost cut (fast-math intrinsics, as the premap
  did) or pass fusion across the dependency chain. Not attempted here.
