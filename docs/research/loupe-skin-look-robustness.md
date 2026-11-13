# Skin-LOOK robustness sweep: reliable / unreliable boundary

Detection + mask-coverage sweep across all 36 rated shots (6+ titles), YuNet CPU at 0.4 confidence,
mid-frame plus 6 temporal samples (0-5s). Local computation; data: `robustness_sweep.json`.

## Category counts

- no-face: 22 / 36
- single-face: 8 / 36
- multi-face: 6 / 36

## Reliable: stable single-face shots (temporal var = 0)

| Shot | mask cov | skin-gate frac | title |
| --- | ---: | ---: | --- |
| v01 | 0.317 | 0.119 | Walter Mitty |
| v08 | 0.193 | 0.122 | Walter Mitty |
| v10 | 0.225 | 0.258 | Lord of War |
| w12 | 0.408 | 0.009 | Arrival |

These detect one face on every sampled frame, mask is stable, no pop. skin-LOOK works as verified
on v10. **This is the regime the feature is reliable in: a single, consistently-detected face.**

## Unreliable / risky

**1. Temporal instability (17 / 36 shots have face-count variance across 6 frames).** Worst:
- v12 (Ratatouille): counts [1,0,0,0,5,9], var 9 — detection swings wildly.
- w08 (Ratatouille): [7,7,6,13,13,6], var 7 — crowd scene, count unstable.
- b06 (Batman): [4,2,2,3,1,0], var 4; b07 (Spider-Verse): [1,1,0,4,4,4], var 4.

Because the mask holds between detections (every 12 frames) and an empty detection zeroes it, these
produce **0<->mask pops**: attenuation snaps on/off at detection boundaries. Animated/crowd scenes
(Ratatouille, Spider-Verse) are worst — YuNet is trained on real faces, struggles with stylized ones.

**2. No-face shots with high skin-gate fraction = missed attenuation.** These have skin-colored
pixels but YuNet detects no face, so skin-LOOK applies nothing:
- b12 (Blade Runner 2049): skin-gate 0.955, no face — almost the whole frame is skin-toned but unattenuated.
- v09 (Sicario): 0.796; w04 (Sicario): 0.537; b03 (Batman): 0.521; v12: 0.488.

These are the **missed-attenuation** risk: a human face the detector misses (dark/profile/stylized)
gets no protection. The high skin-gate fraction confirms skin is present; the detector just didn't
find a face.

**3. Multi-face shots:** mask coverage varies (b06 0.040 to v11 0.747); all have temporal variance.
Multiple faces are detected but inconsistently across frames.

## Boundary summary

- **Reliable:** single real human face, consistently detected (live-action, frontal/lit). ~4/36 here.
- **Unreliable:** animated/stylized faces (Ratatouille, Spider-Verse, Inside Out), crowd scenes,
  dark/profile faces, and any shot where detection count varies frame-to-frame (pop risk).
- **Missed attenuation:** no-face shots with skin present (high skin-gate, zero detection) — the
  feature silently does nothing there.

## Implications for Loupe

- skin-LOOK is a **single-face, live-action, stable-detection** fix. It is not robust to animation,
  crowds, or intermittent detection.
- The temporal pop (0<->mask on detection variance) is a real artifact risk for any shot with
  unstable detection — 17/36 here. A temporal smoothing / hold-last-good-mask policy would mitigate
  it, but that is a separate change not yet implemented.
- Default-off remains safe (byte-identical to base). For Loupe, treat skin-LOOK as an opt-in fix for
  the reliable regime, not a general skin protection.

## Not covered by this sweep

- Actual attenuation magnitude per category (this sweep measured detection/mask coverage, not the
  chroma attenuation on each — v10 is the only shot with full attenuation verification).
- Subjective visibility of the temporal pop on a display.
- Skin-tone variation across ethnicities (the titles here are limited; tight-gate chroma-direction
  coverage may differ for skin tones outside the sampled set).
