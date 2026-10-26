# #27 gamut-occupancy look: revision request (v4 → maths)

**Status:** the statistic in `ext/maths` `docs/v4/04_GAMUT_OCCUPANCY_LOOK.md` and `experiments/v4_formation/gamut_occupancy_look.py` (pinned `f75c27e`) cannot satisfy the user's preferences on our clips, whatever constants are chosen. No constants were installed and #27 is **not ported**. The other decided v4 fixes (#24, #25, #28) are being ported without it.

Full evidence:
- `C:\converter-project\halide-onnx-scene-director\docs\state-aware-execution\results-v4-port-1.md`
- `G:\state-aware\director\v4-port-1\fit.json`
- `G:\state-aware\director\v4-port-1\full-frame-certificate.json`
- Fit tool: `tools/state_aware/fit_v4_gamut.py`.

## What was asked of the statistic
Lower the look on **Barbie Full Trailer 44.56 s** to about 1.15 (the user's pick; 5.1% of pixels outside BT.709 at 1.25 vs 0.9% at 1.15). Keep about 1.25 (±0.02 clip mean) on every clip where the user explicitly preferred 1.25 over stronger colour:

| Clip (`G:\trailers\…`) | Start s | User preferred |
|---|---:|---|
| Spider-Verse | 12.88 | 1.25 |
| Nocturne | 9.05 | 1.25 |
| Hunger Games | 0.50 | 1.25 |
| Civil War | 12.80 | 1.25 |
| Civil War | 19.52 | 1.25 (skin "cooked" at 1.5) |
| Hunger Games | 71.03 | 1.25 (skies) |
| Oppenheimer | 33.50 | 1.25 |
| **Barbie** | **44.56** | **1.15** |

## Why it fails
- **Statistic:** source occupancy `φ` = fraction of lit pixels (Y > 0.02) with BT.709 saturation `1 − min/max > 0.85`. Look rule: `look_eff = 1 + (look − 1)(1 − λ·ss(φ0, φ1, φ))`.
- **Best minimax fit:** φ0 ≈ 0, φ1 = 0.117, λ = 0.312 (floor 1.172). That gives Barbie 1.183, but every 1.25 clip drops 0.02–0.07 below target. Worst normalised residual: 3.3, where ≤ 1 is needed.
- **No function of φ can work:**
  - Allowing **any** non-increasing `look(φ)` in [1, 1.25] (a linear-programming relaxation, broader than smoothstep), keeping all 1.25 clips ≥ 1.23 forces Barbie's mean to be **≥ 1.227**.
  - Over saturation thresholds 0…1 (step 0.001), the best is still **≥ 1.217**.
- **Full-frame certificate:** using every frame of Hunger Games 71.03 s (143 frames) and Barbie 44.56 s (239 frames), preserving that single Hunger Games pick at ≥ 1.23 forces Barbie **≥ 1.222**.
- **Conclusion:** the source scenes the user wants at full colour have saturation occupancy as high as Barbie's. Source saturation occupancy does not separate them.

## What might separate them [INFERENCE: for the maths review, untested]
1. **Measure after formation, not before:** the area pushed outside BT.709 (or P3) at the candidate look. That is what differed for Barbie (5.1% → 0.9%). It makes the look a fixed-point or one-step closed-loop solve.
2. **Spatial extent:** large contiguous saturated regions (production design: walls, sets) versus scattered saturated pixels (signs, costumes, sky gradients).
3. **Hue-specific:** Barbie's excess is magenta/pink. The 1.25 clips are dominated by skin, cyan/teal skies and warm tones. A hue-weighted occupancy, or a per-hue-band look, might fit.
4. **Chroma margin rather than a binary threshold:** how close source chroma sits to the BT.709 boundary, weighted by lightness.
5. **Leave it to the scene director:** keep v4's look fixed at 1.25, and let the learned scene director (SD-net) lower it per shot from the user's preference data. Barbie is one data point; SD learns from all of them.

## Also deferred (no action needed now)
- #26 skin cooks and #29 hue stability are deferred to v4.0.1 per the changelog. The calibration round of 1.25 vs 1.1 on skin (`G:\state-aware\calib4\`) is rendered but not yet scored. It will be re-rendered on v4 for that work.
