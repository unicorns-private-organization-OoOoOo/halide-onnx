# M5 headroom test: two-basis E (JD4 residual + narrow residual)

**Feasibility and movement:**
- Every reported Δ is measured on the final render of the kept iterate, against JD4 rendered at w = 1.
- The optimiser starts at w = sigmoid(6) ≈ 0.9975, not exactly 1. If no feasible step improves halo, the kept state is that start, which still mixes in 0.25 % of the narrow basis. So no frame reports an untouched JD4.
- Mean w is a poor movement measure, because the mixing concentrates on edge pixels. 13 of 22 frames have mean w < 0.99. The other 9 (Ad Astra s0/s58, Clayface, Dune, Hexed, Hail Mary, Spider-Man s53, Cat in the Hat, Oak Street) stay at mean w ≥ 0.993, yet still show measured halo drops (−1.1 % to −11 %) from localised edge mixing.
- Dune's −1.1 % is the smallest effect, and close to the starting point.

`tools/state_aware/proxy/headroom.py`. For each of 22 train stills (one per title, target detail 1.3), a full-resolution mixture map w between JD4's bilateral residual (space 8) and a narrow one (space 4) is optimised directly. This is a per-frame oracle, not a predictor, so the numbers are an upper bound on what a learned controller could get from this basis. Constraints:
- Detail matched within ±0.002.
- Drift, contour and orthogonal energy non-inferior to JD4 within 2 %.
- 200 Adam steps; the best feasible iterate is kept.

## Result (proxy metrics, Δ versus JD4 at matched detail)

- **Halo p99 falls on all 22 frames: median −7.5 %.** The mean is −12.7 %, but excluding Ad Astra s58 it is ≈ −8.6 %; that frame's p99 goes to 0 from a small base and is an outlier.
- Range: −1.1 % (Dune) to −24.7 % (Ahsoka). Absolute: −0.1 to −3.8 PQ codes; halo CVaR −0.1 to −4.8.
- **No other metric gets worse:**
  - Drift falls on all frames (up to −0.047 nits).
  - Orthogonal energy falls on 20 of 22.
  - Contour S1 falls or holds on all frames, with large drops on flat-heavy frames: Oak Street −61, Nocturne −32, Spider-Man −23.
- The mixture stays close to JD4: mean w is 0.92–0.998, so the narrow basis is used locally, at edges.
- Detail error is within ±0.002 on every frame.

## Verdict
- **Against the predeclared gate (≥ 10 % halo p99 reduction):** the median of 7.5 % falls short.
- **Against the falsification question:** the improvement is consistent (22 of 22, Pareto on every metric). This basis family has real but moderate headroom, which is unlike the coarse multiplier in the M5 pilot.
- A learned predictor will recover only part of this oracle gain.

## Next
- Decide whether a ≈ 5–8 % halo reduction with no costs justifies training a full-resolution mixture predictor. It needs local edge features at full resolution, not the 120×68 grid.
- Alternatively, test an analytic edge guard first, e.g. w from local gradient magnitude. If a simple rule captures most of the oracle gain, learning is not needed.

## Analytic edge rule (`tools/state_aware/proxy/edge_rule.py`)
The rule is w = 1 − α·smoothstep(lo, hi, |Sobel v|/8), so the narrow basis takes over on strong edges. The JD4 strength is re-bisected (±1.5 log) to match detail.

| α | edge lo–hi (8-bit codes) | median Δ halo p99 | frames improved |
|---|---|---|---|
| 0.5 | 4–12 | −0.7 % | 17/22 |
| 1.0 | 4–12 | −1.4 % | 18/22 |
| 1.0 | 8–24 | 0.0 % | 14/22 |
| 0.5–1.0 | 16–48 | 0.0 % | 9–10/22 |

- **The best rule gets −1.4 % against the oracle's −7.5 %,** i.e. about a fifth of the attainable gain.
- Drift, contour and orthogonal energy are slightly better on average.
- On a few frames detail cannot be matched to 0.002 (max error 0.017–0.033), because strength rescaling saturates against the cap.
- **Conclusion:** the oracle's useful mixing is not a function of edge magnitude alone. The remaining ~6 % is where a learned full-resolution mixture predictor could earn its keep. That would be a CNN on local full-resolution features (v, |∇v|, both residuals, ramps), predicting w at full or half resolution.

**Re-gated to |detail error| ≤ 0.002:** 21 of 22 frames match under every rule; the same single frame fails each time, with detail 0.010–0.033 low. On the 21 matched frames the best rule (α 1.0, 4–12) gives a median of −1.4 %, improving 17 of 21. The conclusion is unchanged.
