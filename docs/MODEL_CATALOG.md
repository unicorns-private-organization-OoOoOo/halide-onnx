# Model catalog

Friendly names mapped to what each model actually is. Keep this table current whenever a model changes stage, architecture, weights or status.

The only active project goal/roadmap is [GOAL.md](GOAL.md). This catalog records implementations and
historical experiments; old training sources and parked proposals below are not the RC-v1 training
plan. RC-v1 uses explicit intent conditioning and mathematical supervision, not preference fitting.

| Name | What it is | Replaces / drives | Input → output | Trained on | Runtime target | Status | Code / docs |
|---|---|---|---|---|---|---|---|
| **JD4** | Analytic chain, no weights: `D>J>V` — D@4 Gaussian deband, joint slope/headroom-aware detail rule (g_max 3.5), v4 formation V (#24 shadow taper, #25 path-to-white premap with ShotWhite reset at `sa_cutdetect` cuts, #28 p0-only sky gate), common budget projection. Default order in `state_aware_stream`, `state_aware_gpu`, `calib_observe` and `render_calib2.py`; v3 F stays available by passing the order `D>J>F` explicitly | Baseline that every model must beat | SDR gbrp16le or NVDEC NV12/P010 → HDR PQ | — (hand-designed) | GPU-resident V-order decode→encode: ~32–33 ms/frame (~31 fps) at 1920×960 and 1920×872 (1650 SUPER, median two-point slope; scene_white ~1.5–1.6 ms after flat-histogram pass) | Analytic chain shipping on `main`; opt-in `state_aware_gpu` on `scene-director` tested with no production frame host transfers. Blind A/B: picked 11/12 over base F; v4review2 (v3 vs v4): v4 4 + 1 weak, v3 1 weak, rest same/mixed — v4 accepted as default | `state_aware/generators/sa_detail_jd4.cpp`, `sa_formation_v4.cpp`, `state_aware/gpu_main.cpp`, `state_aware/shot_white.cpp`, `tools/state_aware/joint_rule.py`, `docs/state-aware-execution/results-ab-review.md`, `docs/state-aware-execution/results-gpu-resident.md`, `results-v4-port-3.md`, `results-sd-net-3.md` |
| **SD** | Rule-based scene director → SD-net: observer measurements → bounded settings (edge-gain → detail multiplier; outside-709 → v3 look) | JD4's detail strength, v3 look | Rendered HDR + SDR ref → per-shot settings; SD-net: 120x68 grid + prev-frame observer → emult/look | 220 v4 relabels (preference-model argmax, `G:/state-aware/sd-labels-v4/`) | SD-net 1: 1785 params, ~0.1 ms-class AOT CPU+CUDA; observer/probe costs unchanged | First net trained: held-out MAE 0.089 vs constant 0.087 (MISS — no regularization win yet); AOT CPU+CUDA compile-checks pass | `tools/state_aware/sd_preference.py`, `make_sd_labels_v4.py`, `sd_net.py`, `results-sd-net-3.md` |
| **Kintsugi** | Restoration vision model: deband, deblock and detail in one learned stage | D + J (JD4 deband and detail) | Degraded SDR → restored SDR (residual) | Synthetic degradation pairs (8-bit quantisation, low-bitrate re-encode, blur/downscale, grain) of train-split sources; JD4-imitation init | ≤ 10 ms/frame native via ONNX→Halide | PARKED after R1 pilot (builder + 60-pair set + baseline scorer; pilot medians: identity PSNR 69.08 vs JD4 67.81; 20k build + full baseline not done) | `tools/state_aware/make_restore_data.py`, `baseline_restore.py`, `docs/state-aware-execution/results-restore-r1.md` |
| **Gaffer** | Formation-guidance vision model (the director as a model) | v3 look/expansion per region, Kintsugi strength; v3 + budget stay the safety limits | Downscaled SDR (+ previous-frame state, reset at cuts) → 120×68 control maps | Imitate SD, then optimise through the differentiable chain against Loupe | ≤ 1 ms/frame, one forward pass | Planned | — |
| **Loupe** | Critic: corrected pixel-feature BT/GP baselines plus shared-utility BT/PL choice models | Training target for Gaffer (never in the shipped chain) | HDR render (+ SDR source) → score + per-defect contributions + uncertainty | Exact source-matched A/B and slider choices; credits/controls excluded from primary fit | Training only | Corrected refit: 28 hard pairs, 20 sliders; pairwise default gp; PL teacher gate MISS | `tools/state_aware/loupe.py`, `results-loupe-v0.md` (linear BT in `sd_preference.py` kept as baseline) |

## Benched (kept for reference)
| Name | What it was | Why benched |
|---|---|---|
| M5 pilot controller | Coarse 120×68 CNN gain multiplier over E | Learned nothing beyond JD4 (`results-m5-*.md`) |
| Two-basis mixer v2 | Full-res E basis mixer | −1.5 % halo only; not worth the cost |

## Constraints for every shipped model
- It must compile with `halide_onnx_aot` (CPU and CUDA).
- A new emitter is allowed only if it matches ONNX Runtime 1:1 (fixture test).
- Weights ship as `.hxm` (see `docs/encrypted-model-format.md`).

## Notes (parked)
- **Loupe plan:** three layers.
  1. Named defect detectors in perceptual units (ICtCp/ΔE_ITP):
     - baked/orange skin via YuNet faces plus the skin hue band vs the SDR;
     - whites not neutral, or diffuse white far from 203 nit;
     - blacks lifted or crushed;
     - clipped or hue-skewed highlights;
     - memory-colour oversaturation;
     - mood/intent drift against the SDR;
     - banding, halo, noise, blocking.
  2. Graded synthetic damage pairs (skin hue ±2/5/10°, white tint, black lift 0.2/0.5/1 nit, crush, clip, oversaturate): the clean render wins.
  3. User A/B picks with reason tags; Bradley–Terry plus a small image net, active learning, and per-defect threshold calibration.
  Parked until SD ships.
- **Priority:** SD first, as a fast learned model (`sd_*.hxm`) callable from the converter backend.
- **Long-term self-improvement loop (parked):** SD-net/Gaffer explore unlabelled settings, Loupe scores the outputs, and an uncertainty/novelty selector sends the user occasional blind pairs; Loupe retrains on those picks.
  - Guards: fixed safety envelope, a frozen held-out exam (titles plus past picks), small accepted steps, and a blind A/B before any version replaces the previous one.
  - Risks it guards against: reward-model over-optimisation (Gao et al. 2022) and drift from training on its own output (Shumailov et al., Nature 2024).
- **Product nickname** for the final combined model: to be chosen.
- **Queued (after calib5/slider1 are scored): shot-encoder test for Loupe.**
  - Train a small self-supervised image encoder (LeJEPA/SIGReg) on train-split film frames. Positives are "good views": different frames of the same detected shot, plus the same shot in trailer vs film. Views must never vary the HDR rendering.
  - Add its shot embedding to Loupe's features.
  - Accept only if the leave-one-title-out log-loss and accuracy on the hard picks beat the linear BT baseline (14/16, 0.47).
  - Basis: Balestriero & LeCun, "Proving and Improving the Platonic Representation Hypothesis with JEPAs" (arXiv 2610.39302).
- **Queued with the Loupe retrain: PsychoV30-derived features and damage.**
  - Port the cone/A2 coordinates of RenoDX PsychoV30 (Carlos Lopez, MIT) to NumPy, anchored on the ShotWhite scene white.
  - Features: near-neutral A2 radius (white tint), skin A2 direction and purity vs SDR, purity growth vs SDR, and target-cube projection distance (gamut stress).
  - Graded damage pairs: NOT from the shader's own controls (Astra review: coupled effects, and shadows<1 can fold negative). Use the isolated generators from docs/research/psychov30-review.md §3.3 instead (fixed-Yf purity scaling, A2 hue rotation, monotone scalar crush/lift, highlight compression).
  - Keep only what improves leave-one-title-out on the hard picks.
