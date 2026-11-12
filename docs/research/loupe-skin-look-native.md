# Native skin-LOOK face-mask stage: verification and operating point

Branch `skin-look-native`. Adds a low-res `face_mask` buffer to `sa_formation_v4`, bilinearly
sampled, multiplying the existing skin attenuation: `skinAtten = 1 - skin_look * fm * skin`.
`--face-mask` (raw int32 w,h + float32) and `--skin-look` exposed on the stream; other consumers
pass a 1x1 all-ones no-op mask.

## Verification (v10, alpha=0.86, fixed source+base skin population)

- **Confinement:** 18.36M codes changed inside the face region, 0 outside. The mask confines
  attenuation to face regions exactly.
- **Hue tail:** ICtCp p95 |dHue| on face skin drops 9.91 deg (base) -> 2.49 deg (native masked);
  the prototype blend gave 1.50 deg. The native rpxW-scaling mechanism reduces the hue tail.
- **Parity:** all-ones mask vs scalar differs by max 64 raw units = one 10-bit PQ code (1-LSB
  rounding from the bilinear fm multiply). `--skin-look 0` remains exactly byte-identical.

## Operating point: gate-strength multiplier, not fraction-of-boost-removed

The global median `e_eff` is 0 because the ratio distribution is bimodal: the tight `skin` gate
(chroma-direction smoothstep cos 0.996 -> 0.999) covers a minority of face-skin pixels and leaves
the rest untouched. The median is therefore the wrong summary. Gate coverage and the covered/untouched
split are the right ones (v10, alpha=0.86):

- gate coverage (retained ratio < 0.9): **0.392** of face-skin pixels
- median retained chroma-excess ratio among covered: **0.246** (~75% of the LOOK excess removed)
- p95 |dHue| covered: **4.02 deg**; untouched: **1.88 deg**

The hue rotation lives in the covered subset; the untouched pixels never had the rotation problem.
So the knob attenuates exactly the pixels that carry the hue tail (~75% of their excess) and leaves
the rest at full boost. This is "keep some of the boost", not a cap failure. Whole-face effective
attenuation is ~0.30 at alpha=0.86 (coverage 0.39 x covered attenuation 0.73); alpha 0.86 -> 1.0
moves it only ~0.30 -> 0.35.

`--skin-look` is therefore a **gate-strength multiplier**: it scales how hard the covered (rotating)
pixels are pulled toward source, while the face mask confines it spatially. It is not a
fraction-of-total-boost-removed control. Widening the gate to cover more skin is a separate change
if more bulk attenuation is ever wanted; it is not needed for the demonstrated hue fix.

Data: `tools/state_aware/skin_look_verify.py` (renders into `cmake-build-director/loupe-skinlook/`),
`tools/state_aware/skin_look_mask.py` (YuNet face-mask builder).
