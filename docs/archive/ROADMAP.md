# Roadmap

> Archived 2026-11-16. Superseded by [the current SD-net RC goal](../GOAL.md).
> Original location: `docs/ROADMAP.md`. Historical TODOs, priorities and source paths below are retained
> as provenance, not active instructions. Original repository-relative paths remain repository-relative.

Model names follow `docs/MODEL_CATALOG.md` on the `scene-director` branch: JD4, SD/SD-net, Kintsugi, Gaffer, Loupe. Each step ends in something testable or shippable. Near-term goal (1–3): a dynamic, encrypted scene-director model running in the converter backend.

## Done
- ONNX→Halide AOT compiler and runtime; YuNet face detection.
- JD4 analytic chain: deband D@4, joint detail rule, v3 formation, common budget. Blind A/B: picked 11/12.
- Encrypted `.hxm` model weights with an embedded master key (PR #2; `docs/encrypted-model-format.md`).
- GPU-resident pipeline: NVDEC → Halide → NVENC, ≈20 ms/frame at 1920 on a GTX 1650 SUPER (`scene-director`, `state_aware_gpu.exe`).
- Calibration rounds 1–3: 29 user picks in `G:\state-aware\director\preferences.jsonl`; round 4 rendered on v3, not scored.
- Maths v4 research batch in submodule `ext/maths`. #27 (gamut-occupancy look) disabled. ShotWhite slew clamp in maths PR #35.

## 1. Lock v4 formation
- [ ] Native v4 path: #24 shadow taper, #25 path-to-white (scene-white + ShotWhite + premap stages), #28 sky/pastel gate. Fixture parity against `ext/maths`; v3 stays byte-identical behind a flag.
- [ ] Blind v3-vs-v4 review on the clips where each issue was seen (`G:\state-aware\v4review\`).
- [ ] v4.0.1 with Astra in the maths repo: #26 skin cooks, #29 hue stability; re-render round 4 (skin, 1.25 vs 1.1) on v4.
- [ ] Later v4.x: #30 shot-stable amplitude (causal variant), #32 peak guard (cost first), a revised #27 statistic.
- [ ] Make v4 the default formation.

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
