# Loupe faithfulness layer: colour against source, all rated renders

Screening check, not a hue-correction study. Follow-up work must use the `hue-hold-attribution` procedure (native float64 arrays, v4-off/no-hold controls).

## Method

All 36 rated shots and every rendered setting. Source SDR windows were decoded at 4 fps and 320×160, interpreted as BT.709 limited range with gamma 2.4, converted to BT.2020 and scaled to 203-nit reference white. Renders were decoded from PQ BT.2020. Both were compared in ICtCp:

- chroma-weighted hue error;
- saturation ratio, (chroma / I) of the render over the source;
- chromatic ΔE_ITP, which leaves out the intensity term;
- the same on a source-derived skin mask, with an Oklab cross-check for skin.

Data: `cmake-build-director/brightness4-scene-rule/render-colour-stats.json`.

## Results

1. **Brightness controls do not change colour.** Between 1.1/700 and 1.6/1500, per-shot mean hue error changed by a median of 0.00° (range −0.11° to +0.12°), and saturation ratios were identical. Colour behaviour comes entirely from the shared pipeline (LOOK, chroma allocation, v4 fixes). Brightness verdicts are not confounded by colour.
2. **Saturation is raised about 20–30% everywhere** (median per-shot ratio 1.11–1.32; skin 1.17–1.37). That is the intended LOOK 1.25 chroma request, not a defect. The user's brightness2 note on v10, "oversaturated on the face", matches a skin chroma gain of about 1.18 (Oklab).
3. **Skin hue rotates toward yellow on some shots.** Skin hue shifts were positive in both ICtCp and Oklab:

| Shot | Oklab skin shift | Chroma | Verdict at 1.6/1500 |
| --- | ---: | ---: | --- |
| b12 | +10.2° | ×1.03 | uncertain |
| w02 | +7.4° | ×1.04 | usable |
| v10 | +1.9° | ×1.18 | usable (note: face oversaturated, hand "green-ish") |
| b06 | +1.0° | ×1.23 | reject |
| v06 | +1.0° | ×1.26 | usable |
| w11 | +0.3° | ×1.23 | reject |
| w01 | −1.2° | ×1.19 | reject |

The two large rotations, b12 and w02, are dark, skin-dominant shots, and the user did not flag them. The note on v10 is the only explicit hue complaint, and its median skin rotation is small, so a "green-ish hand" would have to be local and is not visible in a median. Whole-image hue error ranged 1.3–10.7° (chroma-weighted mean). The three brightness rejects (3.8–5.1°) sit inside the usable range (1.3–9.2°).

## Interpretation

- **Faithfulness does not explain the brightness rejections.** Colour is identical across the settings the user compared.
- **There are real, measurable skin-hue rotations** of up to about 10° toward yellow on some dark skin shots. The inherited chroma LUT includes an intentional pre-gain rotation (see the hue-attribution notes), so this is not automatically an error. Earlier hue work was rejected because differences were unnoticeable at normal viewing. The v10 note is the first user-reported normal-view skin complaint, so it is a candidate for a properly controlled follow-up, not a fix.
- **As a Loupe rule:** with brightness separated from colour, a faithfulness check can run once per shot independently of the brightness choice. Report skin hue rotation and chroma gain against the source, with thresholds still to be set from user-visible cases. The visibility layer (ColorVideoVDP) can test whether a given rotation is visible.

## Limits

8-bit 320-wide decode at 4 fps; a heuristic YCbCr skin mask; the source EOTF assumed rather than taken from the pipeline's exact linearisation. Dark-scene hue is less reliable. Only one explicit user colour note exists.
