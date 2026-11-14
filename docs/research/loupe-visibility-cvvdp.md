# Loupe visibility layer: ColorVideoVDP on rated brightness pairs

Purpose: test whether a perceptual visible-difference model, rather than a preference fit, explains the brightness verdicts. JEPA was considered and not adopted for this role. Its training objective abstracts away appearance; [arXiv 2611.01815](https://arxiv.org/abs/2611.01815) reports V-JEPA 2 prediction error is dominated by appearance and motion and can fall under whole-clip colour changes.

## Setup

- ColorVideoVDP 0.5.7 ([Mantiuk et al., SIGGRAPH 2024](https://github.com/gfxdisp/ColorVideoVDP)), CUDA, in an isolated venv `C:/converter-project/cvvdp-venv` (torch 2.11+cu128).
- Assumed display: 55-inch 1920×1080 PQ, 1000 cd/m² peak, 10 lux, 2 m (about 3 picture heights): `cmake-build-director/cvvdp/display_models.json`. The user's real geometry is unknown; JOD scales with it.
- Full 144-frame delivered renders, compared pairwise (test vs reference). JOD 10 means no visible difference; lower means larger. Data: `cmake-build-director/cvvdp/results.json`.

## Results

- Identity check: a render against itself scored 10.00.
- **Pairs the user could not judge are predicted invisible.** For every shot where the user marked both settings uncertain or skipped (b03, b09, b12, v04, w09), 1.6/1500 vs 1.1/700 scored 9.83–9.97. w10 (skipped) scored 9.44.
- **Pairs where the verdict changed** (one setting usable, the other rejected; 27 shots): median 9.52 JOD, range 5.74–9.85. Most of the brightness changes the user acted on are under one JOD.
- **The three overshoot rejects** against the accepted alternative: b06 9.41, w01 9.50, w11 9.54. These are typical-sized differences, the same magnitude as accepted improvements elsewhere.

## Interpretation

The visibility model validates one rule: a candidate pair at or above about 9.8 JOD under this display assumption is effectively indistinguishable. The user's own uncertain and skipped verdicts coincide with that band. Loupe can treat such pairs as ties rather than preferences, and should not spend review time on them.

The model does not supply direction. Brightness changes that were rejected and ones that were accepted have the same JOD magnitude, so visibility alone cannot say which side is better. That remains the fixed default plus damage limits. The rejects are visible, so they are not purely invisible-noise judgments as hypothesised for b06; they are visible changes judged negatively on these three shots and positively on most others.

## Limits

One assumed viewing geometry, one reviewer and 6-second clips. JOD is calibrated on distortion datasets, not on intended tone expansion; it measures difference magnitude, not quality.
