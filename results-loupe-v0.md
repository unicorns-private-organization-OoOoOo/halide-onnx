# Loupe v0 results

## Method
Pair features (12): chroma_ratio, output_chroma_rms, apl_ratio, neutralized_fraction, outside_709, outside_p3, above_600, peak_luma_sampled, edge_gain, dark_edge_fraction, face_fraction, source_chromatic_fraction.
Perceptual path (render pairs): ICtCp colourfulness/lightness/contrast HDR vs SDR global + skin/sky/neutral masks; defects: YuNet skin hue drift+chroma (C:\converter-project\halide-onnx-scene-director\ext\pycode\models\face_detection_yunet_2023mar.onnx), near-white tint, black floor, highlight clip, sky hue/gain on v4 chromatic core + v4 observer aggregates. V4 aggregate path used for A/B training since review renders are look-counterfactuals without stored pixels; extract_pair() covers pixel pairs when available.
GP probit Laplace (symmetric B=I+sqrtW K sqrtW), linear+RBF kernel, standardisation fit inside each LOTO fold on real-train only, per-sample weights. Hard A/B used: 8 (+8 graded synthetic damage pairs at feature level: skin_hue_2deg, skin_hue_5deg, skin_hue_10deg, black_lift_0.2nit, black_lift_0.5nit, black_lift_1nit, white_tint, clip). Slider optima: absent, skipped gracefully (censored 1.0/1.6 path ready).
V4 windows matched by title; 3 unmatched skipped. LOTO: fold-local standardisation, damage pairs included in fold-train, majority baseline on real fold-train only. Damage accuracy: leave-one-damage-out (each damage type held out, trained on rest). Calibration: LOTO out-of-fold preds. Outputs: score=P(B>A), per-defect contributions, predictive variance.

## Leave-one-title-out accuracy (hard A/B)
n=8 pairs over 6 titles.
GP Loupe: 0.750. Linear BT: 0.750. Majority: 0.875.

## Damage-pair accuracy (leave-one-damage-out)
0.625 (8 synthetic degradations held out in turn, clean preferred).

## Calibration (LOTO out-of-fold, reliability bins)
[0.0,0.2]: n=3 mean_p=0.0 observed=0.667
[0.8,1.0]: n=5 mean_p=1.0 observed=1.0

## Output contract
per-defect shares: skin=-0.00, black_floor=0.00, white_tint=-0.00, clip=0.00, gamut_sky=0.00, detail=-0.00.
