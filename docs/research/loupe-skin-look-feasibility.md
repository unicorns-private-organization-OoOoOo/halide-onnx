# Skin-aware LOOK: face-capture accuracy and design feasibility

Question: can a skin/face mask capture faces accurately enough to keep most of the LOOK vividness but ease off within the mask, with a soft rolloff?

## What already exists

1. **YuNet face detector in-tree.** `ext/pycode/models/face_detection_yunet_2023mar.onnx` (230 KB), compiled to CPU and CUDA (`yunet_{cpu,cuda}_model`), C++ API `YunetDetector::detect(BgrView)` returning boxes, scores and 5 landmarks (`include/halide_onnx/yunet.h`). Benchmarked at ~120–240 fps inference on CUDA at 1080p. This is a real detector, not a colour heuristic.
2. **A skin protection already in formation.** `sa_formation_v4.cpp` builds a per-pixel skin gate `skinf_` from chroma-direction cosine and luminance, then dips the chroma request on skin via a `deficit` term (`requestAt`, lines 147–161). So the converter already goes easier on skin; the dip is modest and not face-aware.

## Face-capture accuracy (YuNet via OpenCV DNN, same model, mid-frame, 480-wide)

| Shot | Faces | Scores | Colour-skin inside face box | Notes |
| --- | ---: | --- | ---: | --- |
| v10 | 1 | 0.91 | 79% | Face well covered; hand NOT detected (not a face); ear/neck edge missed |
| w02 | 1 | 0.89 | 5% | Lit face found; foreground profile face in shadow missed; candle glow = colour false positives |
| b07 | 4 | 0.91–0.93 | 88% | Multiple faces captured well |
| v01 | 1 | 0.92 | 100% | Clean capture |
| b06 | 3 | 0.57–0.89 | 0% | Faces found but colour-skin elsewhere (dark shot) |
| b12 | 0 | — | 0% | No person (olive wood) — correctly nothing |
| w01 | 0 | — | — | No face |
| w11 | 0 | — | 0% | No detectable face |
| v05 | 0 | — | 0% | Bright landscape, no face |

Data: `cmake-build-director/loupe-hue/yunet_capture.json`, overlays `*.yunet.png`.

## Assessment

- **Faces: yes, accurately.** YuNet finds frontal/tilted faces at 0.9+ confidence and the box covers brow-to-chin well (v10, v01, b07). This is far better than the colour mask, which fired on wood and fabric.
- **Hands and neck: not by face detection.** YuNet is a *face* detector; v10's hand (the user's actual complaint) is outside every box. A face-box-only mask would miss it. Capturing hands/neck needs either a skin-colour gate *anchored* to a detected face (region-grow from the box), or a separate hand/body detector.
- **Dark/profile faces: partial.** w02's shadowed profile face was missed; the lit face was found. Lowering the confidence threshold and adding the profile cascade helps but won't catch every silhouette.
- **The existing skin dip is the right hook.** The formation already modulates the request per pixel; a face-aware term can extend `deficit` rather than adding a new stage.

## Proposed design (not implemented)

A face-anchored skin weight `w(x,y) ∈ [0,1]` modulating the chroma request:

1. **Detect faces** with YuNet per shot (or per N frames, temporally smoothed). Expand each box ~1.4× wide / 1.6× tall to include neck/ears.
2. **Skin weight** = soft face-box falloff (smoothstep from box edge) × the existing chroma-direction skin gate `skinf_`. The face anchor suppresses the wood/candle false positives; the colour gate refines within the box and can region-grow to adjacent hand/neck skin of similar chroma.
3. **Rolloff on LOOK:** effective request `r_eff = 1 + (look − 1) × (1 − α·w)`, with `α` the max attenuation (e.g. 0.5 keeps half the boost on full skin). Smooth `w` spatially (the existing 3×3 prefilter) and temporally (EMA across frames) so there is no hard edge or flicker.
4. **Keep the boost elsewhere:** `w≈0` off skin → full LOOK 1.25; on skin → down to `1 + 0.25×(1−α)`.

This preserves the intended vividness on the scene while easing the saturation/hue tail on faces. It is a taste trade-off (the user has asked to preserve colour richness), so `α` should be chosen by review, not fixed by metric.

## Validation path

- Prototype the weight offline first (Python, on the existing native variants) and render v10/w02/b07 at a few `α` values; measure the skin hue tail and chroma gain reduction vs the off-skin boost retained.
- Confirm with ColorVideoVDP that the change is visible on skin and negligible elsewhere.
- Only then port into `sa_formation_v4.cpp` as an extension of `deficit`, with a `--skin-look` control, default off until reviewed.

## Limits

One mid-frame per shot, 480-wide proxy detection (native is 1920). YuNet recall on dark/profile faces is incomplete; hands need the colour anchor. No GPU parity or temporal stability measured yet. This is feasibility evidence, not a validated feature.
