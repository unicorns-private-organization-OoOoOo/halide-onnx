# Loupe v0 results

## Preflight (slider1/preflight16.json, 20 shots, 1.6 vs 1.25 native + skin)
apl max=1.1000 (budget 1.1); out-of-BT2020 max=0.0; hue p95 max=4.265, hue max=32.691.
skin faces: ["slider18:{'faces': 1, 'used': 1, 'hue_p95_deg': 1.4306942149937114, 'chroma_ratio': 1.0}"].
violations: none real. slider18's flag is a pre-existing x265 MaxFALL container mismatch (127 vs 63), NOT a render violation; its render apl=1.1 exactly at budget, out2020=0.

## Method
Pixel pair features (16 = len(extract_pair) keys): black_floor, colourfulness, contrast, face_count, highlight_clip, lightness, near_white_tint, neutral_colourfulness, neutral_lightness, skin_chroma, skin_colourfulness, skin_hue_drift, skin_lightness, sky_colourfulness, sky_hue_gain, sky_lightness.
Damage pairs on REAL pixels: ~10 slider shots, serial CPU ffmpeg decode of look mp4 -> HDR PQ frames, PQ+matrix inverted to linear BT.2020 nits in numpy; each damage (skin hue +2/5/10deg on YuNet boxes via ICtCp hue rotation [C:\converter-project\halide-onnx-scene-director\ext\pycode\models\face_detection_yunet_2023mar.onnx], black lift +0.2/0.5/1nit, white tint, highlight clip) applied to copies; extract_pair() on (damaged vs clean) and (clean vs SDR-decoded source as SDR ref). A/B rows use the same pixel extract_pair() path on stored A/B render mkvs + SDR source frame (1 frame per render, serial). V4-aggregate 12-dim training path DELETED; feature dim = len(extract_pair). slider.jsonl absent (censored path unused).
GP probit Laplace, grid-searched kernel/noise: sv in {0.25,0.5,1,2} x probit sigma in {0.25,0.5,1} by damage-LODO then LOTO log-loss; best sv=1.0 sigma=0.5, refit. Standardisation fit inside each LOTO fold on combined real-train+damage stats.

## Row census (every explicit hard pick)
| set | clip | pick | disposition | reason |
| calib | sv_look | B | kept | pixel pair ok |
| calib | noc_look | B | kept | pixel pair ok |
| calib | hg_look | B | kept | pixel pair ok |
| calib | dune_det | A | kept | pixel pair ok |
| calib | qp_det | B | kept | pixel pair ok |
| calib2 | pair01 | B | kept | pixel pair ok |
| calib2 | pair03 | B | kept | pixel pair ok |
| calib2 | pair04 | B-weak | kept | pixel pair ok |
| calib2 | pair05 | B | kept | pixel pair ok |
| calib3 | pair05 | A-implied | kept | pixel pair ok |
| calib3 | pair09 | B | kept | pixel pair ok |
| calib3 | pair10 | B | kept | pixel pair ok |
| calib3 | pair11 | B | kept | pixel pair ok |
| review | barbie_full44 | B | kept | pixel pair ok |
| v4review2 | pair03 | v4 | dropped | no stored v4/v3 renders |
| v4review2 | pair05 | v4 | dropped | no stored v4/v3 renders |
| v4review2 | pair06 | v4 | dropped | no stored v4/v3 renders |
| v4review2 | pair09 | v4-weak | dropped | no stored v4/v3 renders |
| v4review2 | pair10 | v3-weak | dropped | ambiguous weak counter-pick, no stored renders |
| v4review2 | pair12 | v4 | dropped | no stored v4/v3 renders |
| calib | cat_look | same | dropped | A==B indistinguishable |
| calib | sv_det | same | dropped | no preference |
| calib | qp_ctl | same | dropped | control A==B |
| calib2 | pair02 | unclear | dropped | unclear |
| calib2 | pair06 | same | dropped | no preference |
| calib2 | pair07 | same | dropped | difference too small |
| calib2 | pair08 | same | dropped | control A==B |
| calib3 | pair01..04,06,07,08 | nopref | dropped | no preference |
| calib3 | pair12 | same | dropped | control A==B |
| v4review2 | pair01,02,04,07,08,11,13 | nopref/same/mixed/unclear | dropped | no explicit directional pick / mixed / control |

## Leave-one-title-out accuracy (hard A/B, pixel features)
n=14 pairs over 14 titles.
GP Loupe: 0.143. Linear BT: 0.857. Majority: 0.857.

## Damage-pair accuracy (leave-one-damage-group-out, real pixels)
0.844 (32 damage pairs, clean preferred).

## Calibration (LOTO out-of-fold)
log-loss=17.763 vs majority(train-rate)=0.410.
[0.0,0.2]: n=12 mean_p=0.0 observed=0.917
[0.8,1.0]: n=2 mean_p=1.0 observed=0.5

## Output contract
per-defect shares: skin=0.18, black_floor=0.11, white_tint=0.16, clip=0.06, gamut_sky=0.18, detail=0.32.
