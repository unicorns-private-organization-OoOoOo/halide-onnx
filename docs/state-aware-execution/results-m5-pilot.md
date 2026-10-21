# M5 pilot: learned residual multiplier on JD4

## Setup
- **Model:** the 16-channel controller, m(x) = 1 + 0.5(2u − 1) on JD4's gain excess, bilinear from the 120×68 grid. It is initialised at m = 1, i.e. exactly JD4.
- **Training:** through the differentiable PyTorch proxy (`tools/state_aware/proxy/`). Parity against the numpy reference: render max 0.07 PQ code; detail, orthogonal energy and drift match to 5 digits.
- **Data:** 132 train stills (6 per title, 22 titles) and 20 validation stills (4 per title, 5 titles). Each frame is calibrated to the JD4 strength that reaches detail 1.2, 1.3 and 1.4.
- **Loss:** augmented-Lagrangian equality on detail_gain_s2 = target. Artifact loss: drift/0.1 + halo CVaR/10 + orthogonal/0.1, plus hinge penalties versus JD4 on contour, halo and orthogonal energy. Small m and TV regularisers.
- **Schedule:** 20 epochs, Adam 1e-3 then 3e-4, 1.9 GB GPU peak, ≈ 1.5–4.5 min per epoch. Run: `G:\state-aware\m5\runs\pilot\`.

## Result (proxy metrics on validation; Δ versus JD4 at the same target detail)

| epoch | detail error | Δ drift (nits) | Δ halo CVaR (codes) | Δ orthogonal | Δ contour S1 |
|---|---|---|---|---|---|
| 1 | −0.0019 | −0.0010 | −0.19 | −0.0010 | −0.14 |
| 10 | −0.0001 | −0.0001 | −0.03 | −0.0001 | +0.13 |
| 20 | −0.0003 | −0.0008 | −0.04 | −0.0002 | −0.01 |

- **The learned multiplier barely moves:** m stays within 0.89–1.04, with a mean of 0.996.
- **Changes against JD4 are about 0.5 % or less:** JD4 drift is ≈ 0.1–0.2 nits, and halo CVaR is ≈ 5–12 codes.
- Epoch 1's larger halo and contour gains came with detail below the target (−0.0019). They are not a real improvement.
- **This fails the predeclared gate** (≥ 5 % drift reduction at matched detail). JD4 stays the best method.

## Interpretation
At fixed detail, redistributing JD4's gain on a 120×68 grid has very little headroom on these metrics. JD4's per-pixel slope and headroom terms already capture the attainable trade-off. A learned model needs a different lever. Candidates:
- Let it control deband strength (channel 1).
- Let it act at full resolution, through a different E basis.
- Change the objective: drift is already small, and the larger remaining artifacts are halo and contour.
