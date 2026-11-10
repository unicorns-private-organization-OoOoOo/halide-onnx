# Overshoot cause check: b06, w11, w01

**Answer: no consistent overshoot mechanism. No fix is proposed.**

The user rejected budget 1.6 / AMP_MAX 1500 on three of 29 definite shots: b06 (The Batman), w11 (Lord of War) and w01 (Walter Mitty). This check compared the delivered HDR renders directly, using existing media only; no new review was needed.

## Method

For all 36 rated shots, every rendered setting was decoded at 4 fps (24 frames, 320×160). PQ luma codes were converted to nits; this is an approximate luminance, suitable for comparisons. Source SDR windows gave region masks: skin (YCbCr skin box), shadows (<0.2), mid-tones (0.35–0.75) and highlights (>0.85). Per render the check recorded mean, p99, area above 300 nits, per-region means and frame-to-frame mean change. Data: `cmake-build-director/brightness4-scene-rule/render-region-stats.json`.

## Results

**The rejected renders were not unusually brightened.** Uplift of 1.6/1500 over 1.1/700, per shot:

| | Mean | Skin | Mid-tones | Highlights |
| --- | ---: | ---: | ---: | ---: |
| b06 (reject) | 1.02 | 1.00 | 1.03 | – |
| w01 (reject) | 1.05 | 1.01 | 1.03 | 1.56 |
| w11 (reject) | 1.25 | 1.03 | 1.07 | 1.98 |
| Usable shots, median (range) | 1.07 (1.00–1.47) | up to 1.84 | up to 1.14 | 1.58–2.60 |

Several usable shots were brightened far more: b07 1.43×, b10 1.41× with skin 1.84×, b01 1.44×, v01 1.47×, w02 1.41× with skin 1.40×, v05 1.45×. Skin, mid-tone and highlight uplift in the rejects all fall inside the usable range. Shadows were unchanged everywhere, and no render showed frame-to-frame instability.

**Rejected versus the accepted render of the same shot:**

- **b06** vs 1.1/1500: mean ratio 1.000, maximum sampled difference 3 nits, 7 of 24 sampled frames differ at all (the earlier dense analysis found a local difference from frame 99). These renders are close to indistinguishable.
- **w01** vs 1.35/1100: mean +1.8%, 0.6% of the area changed by more than 10%, with local highlight increases of up to 316 nits.
- **w11** vs 1.35/1100: mean +8.8%, 4.4% of the area changed by more than 10%, p99 230 → 273 nits.

## Interpretation

The three rejections share no measurable feature that separates them from the 26 usable shots. b06's rejected and accepted renders are nearly identical, so its verdict cannot reflect a visible overshoot. w01 and w11 differ from their accepted alternatives mainly in small brightened highlight areas, but larger highlight uplift was accepted on many other shots. The most economical reading is judgment variability for near-identical or near-threshold stimuli, not a converter mechanism. A targeted fix would be fitting to noise. The retained 1.6/1500 default stands; `--budget-factor 1.1` remains the per-title fallback.

Limits: luma-code nits are approximate, region masks are heuristic and the sampling is 4 fps. A cause confined to a few frames or to perceptual factors (for example face prominence) cannot be excluded with three examples.
