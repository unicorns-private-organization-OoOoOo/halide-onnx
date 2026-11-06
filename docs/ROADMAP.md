# Roadmap

Model names follow `docs/MODEL_CATALOG.md` on the `scene-director` branch: JD4, SD/SD-net, Kintsugi, Gaffer, Loupe. Each step ends in something testable or shippable. Near-term goal (1–3): a dynamic, encrypted scene-director model running in the converter backend.

## Done
- ONNX→Halide AOT compiler and runtime; YuNet face detection.
- JD4 analytic chain: deband D@4, joint detail rule, v3 formation, common budget. Blind A/B: picked 11/12.
- Encrypted `.hxm` model weights with an embedded master key (PR #2; `docs/encrypted-model-format.md`).
- GPU-resident pipeline: NVDEC → Halide → NVENC, ≈20 ms/frame at 1920 on a GTX 1650 SUPER (`scene-director`, `state_aware_gpu.exe`).
- Calibration rounds 1–3: 29 user picks in `G:\state-aware\director\preferences.jsonl`; round 4 rendered on v3, not scored.
- Maths v4 research batch in submodule `ext/maths`. #27 (gamut-occupancy look) disabled. ShotWhite slew clamp in maths PR #35.

## 1. Lock v4 formation
- [x] Native v4 path: #24 shadow taper, #25 path-to-white (scene-white + ShotWhite + premap), #28 sky/pastel gate (maths `dbf0869`, source-chromatic sky protection). Fixture parity against `ext/maths`; v3 byte-identical behind `D>J>F`.
- [x] Blind v3-vs-v4 review (`G:\state-aware\v4review2\`): v4 accepted. It is now the default order (`D>J>V`).
- [ ] v4.0.1 with Astra in the maths repo: #26 skin cooks, #29 hue stability; re-render the skin round (skin, 1.25 vs 1.1) on v4. Start from the leads in `docs/research/psychov30-review.md` §4 on the `scene-director` branch (PR #1).
- [ ] Later v4.x: #32 peak guard (cost first), a revised #27 statistic (see 1b.3).

## 1b. v4 structural improvements (beyond parameter values)
Each ships only if it wins a blind A/B. v4's current look stays the default.
1. [ ] **Regression gate:** a fixed problem-clip set (shadows, whites, skies, skin, saturated sets, dark edges), the native observer metrics, a Loupe score and a blind A/B, required for every v4.x change. Do this first.
2. [ ] **Spatial control map:** formation reads a coarse (e.g. 120×68) look/expansion map instead of one scalar, smoothly upsampled. Fixes "faces want 1.25 while the sets want less" in one shot, and is the interface SD-net and Gaffer drive.
3. [ ] **Output-measured gamut steering:** use the formed output's outside-709/P3 area per shot (the observer already measures it), replacing #27's source statistic.
4. [ ] **Per-shot stable state (#30):** extend the ShotWhite pattern to look and amplitude: hold within a shot, slew-limited, reset at cuts.
5. [ ] **Source-relative skin budget (#26):** bound the purity and hue error formation adds to source skin (YuNet faces plus a hue gate); diagnose already-hot SDR skin separately.
6. [ ] **Radial-only expansion with a hue-error bound (#29):** expansion changes saturation at fixed luminance and hue, within a bounded hue error vs the source (fixes the residual pale-sky drift).
7. [ ] **Detail aware of formation and compression:** no sharpening of compression-block edges in shadows; lower detail where formation lifts. Long-term this becomes Kintsugi.
8. [ ] **Per-shot HDR10+ dynamic metadata:** belongs in the converter backend (section 3).

## 2. Train SD-net (on v4)
- [ ] Preference model (early Loupe) fitted on all calibration picks, plus observer features and YuNet face fraction.
- [ ] Relabel the 220 training shots on v4 renders.
- [ ] SD-net: a tiny network giving per-shot look; detail stays at the JD4 setting. Ops must compile with `halide_onnx_aot`.
- [ ] Validate on held-out titles, then a blind A/B of SD-net vs JD4+v4. It ships only if it wins.

## 3. Ship SD-net into the converter backend
- [ ] `halide_onnx_add_model(NAME sd … ENCRYPT)` → `sd_cuda.hxm`.
- [ ] C++ `SceneDirector(model, path, keys)` with `step(frame, cut) → settings`: causal single pass, slew limit, reset at cuts (`sa_cutdetect`).
- [ ] Wire it into the GPU-resident pipeline. Observer from 2.6 ms to ≤ 1 ms.
- [ ] Integration test on full trailers: measured flicker/pumping, HDR10 signalling, total fps.
- [ ] Release build with the production master key (`docs/licensing.md`).
- [ ] **HDR10+ (ST 2094-40) dynamic metadata in the backend** (`C:\converter-project\just-testing-something-here`):
  - The backend already measures per-frame light (`src/fpl/engine/content_light_measurement.cpp`, percentile MaxCLL/MaxFALL) and injects static HDR10 SEI on keyframes (`src/fpl/video/writer.cpp` `inject_hdr10_sei`, `src/fpl/video/hdr_sei.cpp`).
  - Extend it to per-scene stats on our cuts (`sa_cutdetect`): maxRGB max, average maxRGB and the maxRGB percentile distribution. Fill an `AVDynamicHDRPlus`, serialise it with libavutil `av_dynamic_hdr_plus_to_t35`, and inject it as a T.35 registered user-data SEI (payload type 4) before each frame's slices, the same way as the HDR10 SEI. Also keep the static HDR10 SEI for non-HDR10+ displays.
  - Note that `hevc_nvenc` has no direct HDR10+ input option, hence the bitstream injection.
  - Verify by parsing it back with `av_dynamic_hdr_plus_from_t35` / ffprobe frame side data, and with a playback test on an HDR10+ TV.
- [ ] Merge PR #1 (`scene-director`), split into reviewable PRs where practical.

## 4. Speed: Kintsugi (learned restoration)
- [ ] Resume from R1: a full 20k-pair degradation set (degrade the full frame, then crop), JD4 baseline.
- [ ] Train within the compiler's op set (new emitters only with 1:1 ONNX Runtime fixtures), ≤ 10 ms/frame.
- [ ] Replace D+J; fixes dark-block sharpening. Target: 60 fps at 1920 on the 1650.

## 5. Quality: Loupe and Gaffer
- [ ] Loupe layer 1: defect detectors (skin, white neutrality, black floor, highlights, memory colours, artefacts).
- [ ] Loupe layer 2: graded synthetic damage pairs.
- [ ] Loupe layer 3: user picks with reason tags, active learning, per-defect threshold calibration.
- [ ] Gaffer: per-region control maps (120×68) trained through the differentiable chain against Loupe; v3/v4 and the budget remain the safety envelope.
- [ ] One model with dials: style (natural ↔ vivid), display target (600/1000/4000 nit), content type (live action/animation).

## 6. Long-term self-improvement loop
- [ ] The model explores unlabelled settings, Loupe scores them, and the user sees only uncertain or novel pairs.
- [ ] Guards: fixed safety envelope, a frozen held-out exam, small accepted steps, and a blind A/B before any new version replaces the old one.

## Product and release
- [ ] Licensing and authentication: `docs/licensing.md`.
- [ ] Product nickname (candidates: Daylight, Prism, Lumen, Aperture, Cinematographer, Golden Hour, Dailies).
