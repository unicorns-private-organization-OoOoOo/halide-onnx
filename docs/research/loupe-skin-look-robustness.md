# Skin-LOOK robustness sweep (full-resolution, native-path): reliable / unreliable boundary

**Correction:** an earlier sweep decoded at 480-wide *cropped*, which under-reported YuNet recall.
The shipped GPU path detects on the **full uncropped source frame** (1920/3840), which YuNet resizes
to 640 internally; the crop is applied afterward in `rasterize_face_mask`. This sweep replicates that
(full-res decode, detect, map boxes through crop). Data: `robustness_sweep_v2.json` (v1 = 480-cropped,
superseded). Local computation, no URLs.

## Category counts (full-res, 36 shots)

- multi-face: 15
- no-face: 12
- single-face: 9

The 480-cropped v1 reported 22 no-face / 8 single / 6 multi. Full-res detects faces in **10 shots v1
called no-face** (b03, b08, b02, b10, b01, v12, w01, w05, w06, w09). So YuNet recall is much better
than v1 implied — the earlier "missed attenuation" list was largely a decode-resolution artifact.

## Reliable regime: very narrow

**Only v01** is a stable single-face shot (temporal var = 0 across 6 frames). v10 — the shot the
feature was verified on — is actually **multi-face (2)** at full res with var = 1, not the clean
single-face case v1 reported. The reliable "single consistently-detected face" regime is rarer than
the first sweep suggested.

## Dominant risk: whole-frame over-masking (15 / 36 shots)

At full res, multi-face shots often produce **mask_cov = 1.0** — the expanded face boxes cover the
entire frame. With `skin_look` on, that attenuates skin-gated pixels everywhere, not just faces:
b03 (14 faces), w08 (16 faces), v11 (8), w01 (6), w07 (6), b06/b07 (4), etc. Crowd/animation scenes
(Ratatouille, Spider-Verse, Inside Out, Batman) are worst. This is an **over-attenuation** risk the
480-cropped sweep missed (it under-detected faces, so masks looked small).

## Temporal instability: 28 / 36 shots

Face count varies frame-to-frame on 28/36 shots (worse than v1's 17). Worst: w08 (var 14), b03 (13),
b01 (12), v11 (10). Since an empty detection zeroes the held mask, this produces 0<->mask pops at
detection boundaries. Animation/crowd scenes are worst (YuNet trained on real faces).

## No-face shots (12): genuine missed attenuation

b09, b12, v02-v07, v09, w03, w04, w11. These have no detected face on most frames; skin-LOOK applies
nothing. Some (b12, v09, w04) have high skin-gate fractions, so skin is present but unprotected.

## Boundary summary (corrected)

- **Reliable:** stable single real face, consistently detected — only v01 here. Narrow.
- **Over-masking risk:** multi-face/crowd/animation shots where expanded boxes cover the whole frame
  (mask_cov 1.0) — 15/36. skin-LOOK would attenuate broadly, not just faces.
- **Temporal pop:** 28/36 have detection-count variance; the held-mask zeroing causes on/off pops.
- **Missed attenuation:** 12 no-face shots get no protection.

## Implications for Loupe

- skin-LOOK is **not** a robust general skin protection. At native resolution it over-masks crowd/
  animation scenes and pops on detection variance. The verified v10 fix sits in a regime (few faces,
  mostly stable) that is not the majority of shots.
- Default-off remains safe (byte-identical to base). Treat skin-LOOK as an opt-in fix for stable
  few-face live-action shots, not a general feature.
- Two mitigations are now **implemented** (commits fb0ac86, 9ac0d2d, fc85149), active whenever
  `--face-detect` runs:
  1. **Coverage budget** (`--face-max-coverage`, default 0.5): rasterizes confidence-ordered faces
     one at a time, recomputing union coverage (>0.3), stopping before the next face would exceed
     the budget; if the first face alone exceeds it, its box expansion is shrunk (×0.8 steps, floor
     0.5) until it fits. Box expansion is anisotropic (width ×1.5, height ×1.7, times the shrink
     factor). The budget is **re-enforced on the final smoothed mask before upload** (trim lowest
     values), because EMA blending near the 0.3 threshold can push union coverage over the cap.
  2. **Temporal EMA smoothing** (`--face-smooth`, default 0.5): blends each new mask into a held
     mask (`a*new + (1-a)*prev`), so a missed/empty detection decays gradually instead of snapping
     to zero — kills the 0<->mask pop.

  Verified on b03 (14-face crowd): raw coverage 0.63-0.70 -> capped <=0.5; smoothed coverage that
  rose to 0.559/0.507 is trimmed back to 0.500. Feature-off (`--skin-look 0`) stays byte-identical.
  **Verification method:** a corrected Python replica of the C++ mask logic (OpenCV YuNet xywh
  converted to xyxy), not an end-to-end C++ `face_mask` dump. The replica matches the C++ algorithm
  but is not a pixel-exact dump of the shipped buffer.

## Not covered

- Actual attenuation magnitude per category (only v10 has full chroma verification).
- Subjective visibility of over-masking / temporal pop on a display.
- Skin-tone variation across ethnicities (limited titles; tight-gate chroma-direction coverage may
  differ outside the sampled set).
