# Loupe lint v2: calibrated against visibility and crops

Follow-up to v1. Three fixes were applied and every surviving flag was checked against a perceptual visibility map, a frame strip, or a crop before being called a candidate. Data: `cmake-build-director/loupe-lint/results-v3.json` (colour/clipping/pumping, face-gated), `structure/rerun/structure.json` (banding with step sizes), `structure/pairs/*.regionmap.*` and `*.pumping.png`.

## Fix 1 — skin mask gated to detected faces

The v1 YCbCr skin box fired on warm walls, wood and fabric. v2 keeps only connected, compact skin-coloured components whose centre falls near a Haar face box (frontal + profile, histogram-equalised, sampled every 4 frames). Effect on the 36 rated shots:

| Rule | v1 fires | v2 fires |
| --- | ---: | ---: |
| skin_hue_drift | 18 | 2 |
| skin_chroma_excess | 5 | 0 |

The two survivors are real faces:
- **v10** (the user's one explicit skin complaint): worst face block +9.6° hue, p95 11.5°, chroma ×1.31. The crop is a face/hand by a phone. This is the first lint flag that matches a user-reported defect.
- **w02**: worst face block +12.6°, p95 13.8°, chroma ×1.26. A dark skin-dominant shot the user rated usable without a note.

b12 (olive wood, no person), b02, b07, b06, w01, w11 all stopped firing — confirmed false positives by crop inspection. The face gate is the reason; colour alone cannot separate warm wood from skin on monochromatic scenes.

## Fix 2 — banding count is not banding

v1 read `contour_ref_density` 122–1000 as "strong banding". With step sizes recorded and a per-region ColorVideoVDP map:
- **w01** had the maxed count (1000/1000 positions, 7.6-code mean step) but its visibility map is diffuse fine speckle (grain removal) plus a few thin edge strokes. Region p99 0.17, max 0.41, **no axis-aligned step contours**. The count was a detector artifact on a clean source, exactly as predicted.
- **b08** had the lowest aggregate JOD (9.57) and the highest local visibility (region max 0.71, mid-frame), yet still no banding structure.

So the contour count neither measures banding nor predicts visibility. It is dropped as a gate. The detail-on vs detail-off aggregate JOD for all 12 flagged shots is 9.57–9.87 — a small visible change, dominated by grain removal, not banding.

## Fix 3 — pumping detector catches content, not adaptation

The five rated "brightness_pumping" fires were inspected as source/render frame strips around the largest in-shot ratio jump:
- **w12** (Δ0.46): a real cut (helmet close-up → black frame with a white square) that the 0.08 cut threshold missed.
- **w06** (Δ0.18): a real cut (wide → close-up), same threshold miss.
- **w10** (Δ0.24): the "Accelerate" subtitle appearing in both columns; bright text shifts the frame mean.
- **b10** (Δ0.14): a small bright element entering at the frame edge; same shot, no cut.
- **b01** (Δ0.27): 35 detected cuts; residual jump is content.

None is converter-side adaptation pumping. The rule needs a better cut detector (the native `sa_cutdetect`) and a subtitle/bright-object guard before it can mean anything. As written it is not usable.

## What survives as a real candidate

- **v10 skin hue/chroma drift** — matches the user's report; the only flag with human corroboration. Worth a controlled hue-attribution follow-up (see the hue-hold-attribution procedure), not a fix yet.
- **w01 / b10 new_clipping** — 0.2% of pixels within 0.5% of peak where the source was not near white. Small, and not yet shown visible; needs a highlight-region visibility check.
- **Grain removal** — real and consistent (flat grain → ~0.3 codes) but only ~9.6–9.8 JOD in aggregate; not shown objectionable.

## Net

Lint v2 is a usable screener for skin colour (face-gated) and clipping. The banding and pumping rules are not yet trustworthy and are disabled as gates pending a real cut detector and a banding-specific detector (CAMBI). No threshold has been baked from an unverified count. The single human-corroborated defect is v10's skin shift; everything else is either a false positive now removed or a small change of unknown perceptual weight.
