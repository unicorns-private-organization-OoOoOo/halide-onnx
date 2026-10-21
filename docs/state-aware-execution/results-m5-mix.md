# M5b: learned full-resolution two-basis mixture (validation titles, detail 1.3)

`tools/state_aware/proxy/train_mix.py`.
- **Model:** a 3-layer 3×3 CNN (16 channels, ≈ 2.5k parameters). Per-pixel inputs: v, |∇v|, both residuals and both ramps. It outputs the mixture w between JD4's bilateral residual and the narrow (space 4) one.
- **Training:** 132 train stills. Loss: halo CVaR relative to JD4, augmented-Lagrangian detail equality, and non-inferiority hinges on drift, contour and orthogonal energy.
- **Validation:** 20 stills from the 5 validation titles, 15 reachable at detail 1.3. Strength is re-bisected per frame so detail matches JD4 within ±0.002; frames with non-finite halo are excluded.

## Run 1 (`mix`): fixed strength during training
Epoch 1 reached a median of −5.3 %, then the model backed off to w ≈ 1: −0.2 % at epoch 15. The detail constraint at fixed strength penalised any blend that lowered detail, and undoing the blend was the cheapest fix.

## Run 2 (`mix_s`): per-frame learnable strength nuisance (±0.5 log) during training

| epoch | median Δ halo p99 | improved | mean Δ drift (nits) | mean Δ contour S1 | mean Δ orthogonal |
|---|---|---|---|---|---|
| 1 | −4.9 % | 11/13 | −0.010 | +0.74 | +0.0001 |
| 7 | −17.0 % | 13/13 | −0.028 | −11.9 | −0.0086 |
| 10 | −5.1 % | 14/14 | +0.0056 | −1.75 | −0.0022 |
| 15 | **−8.6 %** | **13/13** | +0.0036 | −5.66 | −0.0032 |

Epoch 15, per frame:
- **Halo p99 falls on every frame,** from −0.5 % to −11.9 %.
- **Drift is mixed:** from −0.003 to +0.023 nits; 8 of 13 frames are worse, mostly by under 0.004 nits.
- Contour and orthogonal energy improve on average.

**The blend really moves (not a strength-only effect):**
- On edges (|∇v| > 4 codes), mean |w − 1| is 0.10–0.21 on 2012, Stick and Batman.
- On Top Gun s3 and Toy Story s53, w stays at 1, i.e. no change.
- Evaluation re-bisects strength for any w, so a w = 1 model would score about 0 %.

## Verdict
- **On held-out titles the learned mixer matches or beats the per-frame oracle measured on train frames (−7.5 %).** It clears the ≥ 10 % gate only on the frames where it is strongest; the median is −8.6 %.
- Contour and orthogonal energy improve; drift costs up to +0.02 nits on a few frames.
- **Caveats:**
  - The validation curve is noisy across epochs (−2.5 % to −17 %). Only 13–14 frames from 5 titles are used, and epoch selection on this set would overfit it.
  - The proxy is not the native chain.
  - Single target (1.3) only.

## Next
1. Fix the training noise (lower learning rate or EMA weights) and pick the final epoch by train loss, not validation.
2. Evaluate the final model on more validation stills (all 5 titles × 12) at targets 1.2, 1.3 and 1.4, with title-clustered CIs.
3. Add a drift hinge weight so the +0.02-nit frames are held to non-inferiority.
4. If it holds, port the two-basis E and the mixer to the native chain and run the sweep and visual crops.
