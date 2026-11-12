# v10 skin hue attribution: the chroma request, not a defect

v10 (Lord of War, 1177.051 s) is the user's one explicit skin complaint ("oversaturated on the face, hand looks green-ish"). Lint v2 flagged it: worst face block +9.6° ICtCp hue, chroma ×1.31. This check asks whether the converter introduced the shift or it is the intended vividness / source grade.

## Method

Native stream, 144 frames at 1920×804, identical source decode and budget 1.6 / AMP 1500 / peak 1000 for every variant. Scored frame-by-frame in float64 linear nits on a fixed source skin mask (face-gated, 70,187 low-res skin pixels), in both Oklab (relative XYZ, white Y=1) and ICtCp. Hue is the angular change of the chroma vector source→render; chroma gain is the ratio of chroma magnitudes. Variants:

- **candidate** — D>J>V, LOOK 1.25, ptw+taper+sky (the shipped render)
- **no_ptw** — path-to-white off
- **no_fixes** — ptw+taper+sky all off
- **look1** — LOOK 1.0 (unit chroma request), fixes on
- **detail_off** — V only (formation, no D/J detail)

Data: `cmake-build-director/loupe-hue/v10.attribution.json`.

## Result

| Variant | Oklab hue med | Oklab hue p95 | Oklab chroma × | ICtCp hue med | ICtCp hue p95 | ICtCp chroma × |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| candidate | −0.14° | 10.0° | 1.14 | +1.47° | 11.6° | 1.25 |
| no_ptw | −0.14° | 10.0° | 1.17 | +1.48° | 11.6° | 1.27 |
| no_fixes | −0.14° | 10.0° | 1.17 | +1.48° | 11.6° | 1.27 |
| detail_off | −0.14° | 10.0° | 1.13 | +1.46° | 11.6° | 1.25 |
| **look1** | **−0.46°** | **1.1°** | **0.98** | **−0.66°** | **1.8°** | **0.97** |

Mean luminance ratio is 1.606 for every variant, so brightness is held constant; the differences are pure chroma.

## Interpretation

1. **The hue rotation is caused by the chroma request (LOOK 1.25), nothing else.** Turning off path-to-white, all v4 fixes, or the entire detail stage leaves the hue tail unchanged (p95 ≈ 10° Oklab / 11.6° ICtCp). Setting the request to 1.0 collapses it to ≈ 1° / 1.8°. Per the hue-attribution principle, luminance scaling alone cannot rotate Oklab hue at fixed direction; the rotation comes from the chroma allocation that LOOK drives.
2. **It is the intended vividness, not a renderer-added error.** At unit request the chroma ratio is ≈ 0.97–0.98 (essentially unity) and hue is preserved. The +25% ICtCp chroma and the hue tail are exactly what LOOK 1.25 asks for. This matches the earlier finding that LOOK raises saturation ~20–30% by design.
3. **The median hue is near zero; the complaint is the tail.** The "green-ish hand" is a localized high-chroma skin pixel in the p95 tail (≈ 10°), not a whole-face cast (median −0.14° Oklab). The face-gated lint block worst of +9.6° is that tail.
4. **Not path-to-white, not detail, not the v4 fixes.** Those stages are exonerated for this shot.

## Conclusion

v10's skin shift is the designed LOOK 1.25 chroma enhancement acting on already-warm skin, producing a visible hue tail on the most saturated pixels. It is not a defect introduced by detail, path-to-white or the fixes, and it is not a source-grade error (unit request preserves source hue). The user's perception is real but it is the intended vividness overshooting on warm skin.

No converter change is warranted on this evidence. A remedy would mean reducing LOOK or adding a skin-aware chroma cap, which is a product/taste decision (the user has consistently asked to preserve colour richness), not a bug fix. The earlier hue-hold work was already rejected because normal differences were unnoticeable; this is the same class of effect. Retain as research; do not "fix" the chroma request to chase one tail observation.

Limits: one shot, one reviewer note, 1920-wide native formation (not the 320-wide proxy of the old maths study), float64 scoring. The face mask is heuristic; the tail is reported on a fixed source mask so no candidate loss is hidden.
