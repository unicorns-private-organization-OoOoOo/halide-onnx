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

## Fixed alpha suffices — no adaptive loop needed

Tested whether a fixed `--skin-look 0.86` hurts clean shots under the native tight gate
(`cmake-build-director/loupe-skinlook/test_fixed_alpha.py`):

| Shot | face-skin untouched | hue p95 base -> masked |
| --- | ---: | --- |
| b07 | 98.2% | 2.71 -> 2.70 deg |
| v01 | 78.7% | 2.27 -> 2.28 deg |

The tight gate leaves clean shots essentially alone (hue tail unchanged, bulk chroma preserved),
while fixing problem shots (v10 9.91 -> 2.49 deg). A fixed `--skin-look` is therefore sufficient;
the two-pass per-shot adaptive loop (stage 3) is unnecessary. The prototype's 5/12 deg thresholds
were calibrated on its broad YCbCr mask and do not transfer to the native face-core tail anyway.

Data: `tools/state_aware/skin_look_verify.py` (renders into `cmake-build-director/loupe-skinlook/`),
`tools/state_aware/skin_look_mask.py` (YuNet face-mask builder).

## Stage 2: auto YuNet face detection in the GPU path (commit 79e4bff)

`state_aware_gpu --face-detect [--face-every N] [--skin-look 0..1]` now detects faces itself:
it downloads the decoded NV12/P010 frame (BT.709 gamma, YuNet's expected input), runs the **CPU**
YuNet model sparsely (every 12 frames), rasterizes a soft face mask with crop scaling, and uploads
it to the formation. CPU model avoids the shared-CUDA-context interaction NOTES.md flags. Weights
(`yunet_cpu.hxm`) are staged next to the exe by a POST_BUILD copy.

Verified on v10 (4:4:4 `--dump-pq`, before -> after `--skin-look 0.86 --face-detect`):

| Region | hue p95 | hue mean | chroma ratio vs source |
| --- | --- | --- | --- |
| Face core (mask > 0.3) | 9.99 -> 2.82 deg (-72%) | 2.0 -> 0.94 deg | 1.217 -> 1.16x |
| Skin-colored outside face box (incl. hand) | 1.71 -> 1.71 deg (unchanged) | 0.82 -> 0.82 deg | unchanged |

**Hand/neck region-grow: investigated, reverted (feature is face-only by decision).** A region-grow
rasterizer (grow the face seed into connected skin-colored pixels) was built and ablated on one build
(`--no-grow` vs grow, same detection/frames, 4:4:4). It reaches the hand spatially but does **not**
attenuate it:

| Region | chroma ratio face-only | chroma ratio grow | tight-gate coverage |
| --- | --- | --- | --- |
| Face core | 1.163x | 1.162x | 33% |
| Hand (skin outside face box) | 1.297x | 1.295x | 8% |

Chroma ratio (the attenuation metric) is unchanged on the hand. The formation's internal `skin` gate
is a tight chroma-direction smoothstep (cos 0.996 -> 0.999) firing on only ~8% of hand pixels vs ~33%
of face pixels, so `skinAtten = 1 - skin_look*fm*skin` stays ~1 on the hand even when the mask reaches
it. The tight gate, not the mask, limits attenuation. An earlier "hand -29%" claim was wrong (different
pipelines + hue metric); retracted. The grow code and `--no-grow` toggle were removed; the shipped
feature is face-only. Attenuating the hand would require widening the formation's tight skin gate (a
separate change affecting the LUT theta/kappa path), which was declined.

Crop scaling verified end-to-end on b07 (3840x2160, crop 3840x1634 -> 1920x816): 1 face detected and
mapped correctly through the crop.

**Measurement caveat (isolated on v10, same build/frame, identical 4:4:4 decode):**

| Stage | face-skin hue p95 |
| --- | ---: |
| `--dump-pq` (formation+project, 4:4:4) | 2.72 deg |
| `--dump-p010` (encoder input, 4:2:0) decoded to 4:4:4 | 7.94 deg |
| p010 re-encoded lossless NVENC (qp0) | 10.34 deg |
| p010 re-encoded lossy NVENC (cq16) | 15.67 deg |
| GPU output mkv (lossy cq16) | 18.83 deg |

The formation is correct (2.72 deg). The unweighted hue-tail inflation through the encode chain is
**a near-neutral metric artifact, not boundary mixing or an encoder defect.** Stratifying |dHue| by
render chroma magnitude on the same 4:4:4 vs simulated-4:2:0 frame (v10 skin pixels):

| Render chroma band | n | hue p95 4:4:4 | hue p95 4:2:0 | inflation |
| --- | ---: | ---: | ---: | ---: |
| 0.01-0.02 (near neutral) | 112k | 3.01 | 21.50 | +18.49 |
| 0.02-0.04 | 822k | 1.98 | 5.01 | +3.03 |
| 0.04-0.08 | 177k | 1.51 | 6.37 | +4.86 |
| 0.08-0.16 | 167k | 1.96 | 3.44 | +1.48 |
| 0.16+ (saturated) | 51k | 8.95 | 8.34 | -0.61 |

The inflation sits entirely on the lowest-chroma pixels; saturated skin is unaffected **by
subsampling** (not "clean" — see residual below). Hue angle is ill-conditioned near neutral, and
skin-LOOK attenuates chroma toward neutral, so a tiny absolute chroma perturbation becomes a large
angle on short chroma vectors.

**Residual:** the 0.16+ band still carries 8.95 deg hue p95 in 4:4:4 *after* skin-LOOK. The aggregate
tail dropped (9.99 -> 2.82 deg face-core), but the most saturated skin pixels retain real hue
rotation that alpha=0.86 does not remove — that is the part of the v10 face complaint the fix leaves
behind. "Saturated skin unaffected" refers only to the subsampling inflation, not to the conversion
being hue-clean there.
Chroma-weighted mean |dHue| is 1.14 -> 1.63 deg (modest +0.49), vs the unweighted p95 jumping
2.12 -> 6.75. **Fix the metric, not the encoder:** use chroma-weighted hue error or exclude cr < ~0.02-0.04.
The accurate measure of the conversion is the 4:4:4 `--dump-pq` with a chroma-weighted or
near-neutral-thresholded hue metric. Prior brightness colour/visibility measurements taken on the
encoded mkv include this artifact; relative comparisons between settings remain valid (same chain),
but absolute unweighted hue-tail numbers on mkv overstate the effect. No encode change is warranted.

Stage 3 (two-pass adaptive alpha) is unnecessary per the fixed-alpha result above.

## No-face behavior and testing gaps (not yet broadly verified)

**No-face = no attenuation, not whole-frame.** `rasterize_face_mask` starts `buf` all-zero; empty
detections leave it all-zero, so the mask is all-zero and `skinAtten = 1 - skin_look*0*skin = 1`
(no attenuation). All-ones exists only at init (before the first detection) or without
`--face-detect`. The mask holds its last value between detection frames (every `face_every`).

Real no-face risks (to test, not whole-frame false positives):
- **Missed attenuation:** a face YuNet fails to detect (dark/profile/small) gets no skin-LOOK.
- **0<->mask pop:** an intermittent empty detection would snap the held mask to all-zero. Now
  mitigated by EMA smoothing (below): the mask decays toward zero instead of snapping.

**Verified so far (narrow):** v10 (single face, problem shot), b07 (3840->1920 crop, clean),
v01 (clean). Feature-off byte-identical to base; all five consumers build.

**Not yet verified:** multi-face shots; no-face shots; profile/dark/small faces (YuNet recall);
varied skin tones / chroma directions (tight-gate coverage); cross-title generalization (2 of 6
films); temporal stability across cuts / face motion (the 0<->mask pop); subjective 4:2:0 deliverable.

## Crowd/pop mitigations (commits fb0ac86, 9ac0d2d, fc85149)

Active whenever `--face-detect` runs (`state_aware_gpu` only):
- `--face-max-coverage C` (default 0.5, in [0,1]; 0 or 1 disables): confidence-ordered faces are
  added one at a time; the next face is skipped once union coverage (mask > 0.3) would exceed C. If
  the first face alone exceeds C its expansion shrinks (×0.8 steps, floor 0.5). Expansion stays
  anisotropic: width ×1.5, height ×1.7.
- `--face-smooth A` (default 0.5, in [0,1]): `held = A*new + (1-A)*held` at each detection frame.
- The coverage budget is re-enforced on the smoothed mask before upload (values below the
  budget-quantile are zeroed), because blending can push coverage over C.

Verified on b03 (14-face crowd, frames 0-5): raw coverage 0.63-0.70 -> capped <= 0.5; smoothed
0.559/0.507 -> 0.500 after enforcement. `--skin-look 0` remains byte-identical. Verification used a
corrected Python replica of the C++ mask algorithm (OpenCV YuNet xywh -> xyxy), **not** an
end-to-end dump of the shipped C++ `face_mask` buffer; subjective visibility not checked.

**For Loupe:** safe to re-enable with skin-LOOK default-off (byte-identical to base), treating it as
a verified single-point fix, not a general robust skin protection. Broad robustness testing is the
next goal before relying on it across scenes.

## Default on in `state_aware_gpu` (user decision, 2026-11-14)

`state_aware_gpu` now defaults to `--skin-look 0.86` with YuNet face detection on.
- Off: `--skin-look 0` (also disables detection; byte-identical to base).
- Whole-frame skin gate without faces: `--no-face-detect` (all-ones mask).
- `state_aware_stream`, `state_aware_chain`, `calib_observe`, `v4_probe` and the Python research
  render tools are unchanged (off), so rated sessions and the meters protocol stay reproducible.
  `gpu_resident_check.py` pins `--skin-look 0` because it compares GPU against the stream.
- Basis: v10 9.91 -> 2.49 deg and clean-shot checks above; not validated on the rated set.

Verified on v10 (`D>J>V`, 2 s, lossless-HEVC local clip; `cmake-build-director/skin-look-default-check/`):
`--skin-look 0` is deterministic and its output is independent of the face mask (with/without
`--no-face-detect` byte-identical), so off reproduces the pre-change formation exactly; the default
differs from off (protection engages) and `--no-face-detect` differs from the default (face gating
active). A GPU-vs-stream PQ gap of 37 codes on this clip is a decode-path difference, not a skin-LOOK
effect; GPU/stream byte parity is covered by `gpu_resident_check.py` on its own cases.
