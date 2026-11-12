# Skin-LOOK rolloff prototype: alpha sweep results

Offline emulation of easing the LOOK chroma boost on face-anchored skin while keeping it elsewhere.
`out = look1 + (1 − α·w)·(candidate − look1)`, where `candidate` is the native LOOK 1.25 render,
`look1` the native unit-request render, and `w ∈ [0,1]` a YuNet-face-anchored, chroma-gated,
spatially smoothed skin weight. At α·w = 1 a skin pixel equals the unit-request render (boost
removed, hue direction preserved); off skin (w ≈ 0) it stays the full candidate. This is the
first-order effect of reducing the request on skin, not a native formation re-render.

Native 1920-wide decode, 144 frames, scored frame-streamed in ICtCp; near-neutral pixels
(chroma < 0.01) excluded from the hue metric. Data: `sweep.json`; graphs `sweep_graphs.png`,
`tradeoff.png`; crops `<shot>.compare.png` (source / α=0 / α=0.5 / α=1).

## Results

| Shot | Faces | Skin hue p95 α=0 → α=1 | Skin chroma α=0 → α=1 | Off-skin chroma (all α) |
| --- | ---: | --- | --- | ---: |
| v10 | 144 | 11.8° → 2.5° | 1.23 → 1.03 | 1.21 |
| w02 | 197 | 13.4° → 6.9° | 1.20 → 0.99 | 1.15 |
| b07 | 349 | 1.4° → 1.7° | 1.25 → 1.03 | 1.17 |
| v01 | 144 | 1.4° → 0.9° | 1.25 → 1.01 | 1.25 |

At α = 0.5: v10 hue tail 6.0° (chroma 1.12), w02 9.7° (1.08), b07 1.4° (1.14), v01 0.9° (1.13).

## Findings

1. **The rolloff works and is local.** Skin chroma falls ~linearly from the LOOK boost (~1.2×) toward
   unity as α rises; off-skin chroma is flat at the full boost for every shot. The boost is removed
   only on face-anchored skin.
2. **It fixes the hue tail where there is one.** v10 (the user's complaint) drops 11.8° → 2.5°
   (−79%); w02 13.4° → 6.9° (−48%). b07 and v01 had no hue problem (~1.4°) and stay low.
3. **No near-neutral collapse.** With the faithful request-reduction emulation, neutralized fraction
   is 0.0 at every α — hue direction is preserved, unlike the earlier chroma-to-zero attempt that
   produced 80°+ near-neutral noise.
4. **The trade-off is the skin boost itself.** Removing the hue tail means giving back most of the
   skin saturation. At α=0.5, v10 keeps a 1.12× skin boost (about half) with the tail halved; at
   α=0.75 it keeps 1.07× with the tail at 3.9°. w02 needs higher α for the same tail because its
   starting tail is larger and partly source/scene-driven (dark, profile face).
5. **b07's slight tail rise (1.4° → 1.7°)** is within noise on an already-clean shot; not a concern.

## Recommended starting point

α ≈ 0.5 as a conservative default for review: it halves the v10 hue tail (11.8° → 6.0°) while
keeping a visible 1.12× skin boost and the full off-skin vividness. α ≈ 0.75 if the tail must be
near gone (v10 3.9°) at the cost of most skin boost. The choice is a taste trade-off against the
colour richness the user has asked to preserve, so it should be set by viewing the comparison
crops, not by metric alone.

## Caveats

- Emulation on native renders, not a native formation re-render; the real `deficit` hook in
  `sa_formation_v4.cpp` would need to reproduce this behaviour and be re-verified.
- w02's residual tail at α=1 (6.9°) suggests part of its shift is not removable by request reduction
  alone (source grade / dark profile face). YuNet missed the shadowed profile face; recall on
  dark/profile faces is incomplete.
- Hands are only captured where the chroma gate region-grows from a face box; v10's hand was not
  reliably in the mask. A hand-aware extension is future work.
- One mid-frame crop per shot for visual inspection; temporal stability of the weight not yet
  measured (the weight is computed per frame here, smoothed spatially only).

## Next step (not done)

If the user accepts the trade-off, port the weight into `sa_formation_v4.cpp` as an extension of the
existing `deficit` term with a `--skin-look α` control (default 0 = off), wire YuNet into the GPU
path, and re-verify hue/chroma and temporal stability on the rated shots before any default change.
