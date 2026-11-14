# Chroma critic: frozen synthetic-data generation protocol

Status: **FROZEN for generation** (approved). Executable companion to
`maths/docs/CHROMA_SYNTHETIC_DATA_PROTOCOL.md` (the calibration proposal). This protocol narrows that
proposal to the part that can run now: **model-scored synthetic stimuli + the proved prediction tests
P1–P6**. Observer calibration (2AFC detection thresholds, preference ratings) needs human raters and
stays deferred; nothing here claims observer validity or a calibrated JND.

## 1. Scope and certification boundary

- Generate controlled chromatic perturbations, score them with the C++ port
  (`evaluate_critic`, `src/chroma_critic.cpp`), and test the predictions the Lean theorems imply.
- The config below is **research/nominal**, not perceptually calibrated. Absolute response values
  (e.g. a peak of 428) are model units, not JNDs. The trustworthy outputs are the qualitative signals
  (exceedance fraction, profile-set status, radial-vs-hue split) and the pass/mismatch of P1–P6.
- A prediction mismatch is a **model/observer or port finding**, not a proof error. Report it; do not
  silently retune the config to make a test pass.
- Visibility ≠ undesirability. No preference label, no oversaturation verdict, no rejection boundary.

## 2. Frozen configuration (version `synth-v1`)

Serialize this with every stimulus. Values are declared nominal; `λ, μ, C_*` are swept where noted.

| field | value |
|---|---|
| `hcal` | BT.2100 RGB→LMS, rows `(1688,2146,262),(683,2951,462),(99,309,3688)` / 4096 |
| profile set `P` | singleton nominal `{L=100 nit, f=2 cpd, A=10 deg², ω=0, e=0, φ=90}` |
| `chroma_scale` (= C_*) | 0.05 chroma units — the port uses `chroma_scale` as the pedestal scale `cstar` (`src/chroma_critic.cpp:240`); F6 sweeps μ |
| `reliability_threshold` τ_C | 0.01 (ICtCp chroma units) |
| `log_regularizer` ε_C | 0.01 (chroma units) |
| `disc_radius` r | 1 deg (F4 sweeps r) |
| `band_masking` | λ=1, μ=0 base (F1/F5 sweep λ; F6 sweeps μ) |
| `coarse_masking` | λ=0, μ=0 (declared zero coarse masking) |
| `roundoff_u` / `roundoff_eta` | 2⁻⁵³ / 1e-12 |
| `mode` | `source_appearance` |
| coverage/tail cutoffs | global min 0; tails t_abs=t_chord=0.01, t_angle=0.1 rad |
| skin weights | empty (skin region unavailable; global only) |

castleCSF coefficients and disc constants (`A_d=2.42437`, `β_d=3.01142`, 64 disc frequencies
0.125–16 cpd) are the pinned port constants; do not refit them.

## 3. Stimulus families and grids

Each stimulus is a 64×64 absolute display-linear RGB pair (reference, candidate), 4096 pixels.
Perturbations are synthesized in ICtCp at **matched intensity I** (PQ-encoded luma held fixed), then
converted to RGB via the inverse path (§4). F1–F6 run on **smooth** and **textured** backgrounds.
Textured = sinusoidal chroma modulation at the profile frequency (2 cpd); smooth = constant patch.

| family | grid | mechanism / prediction |
|---|---|---|
| F1 gain-only | g ∈ {0.5,0.8,1.0,1.2,1.5,2.0,3.0}; C_s ∈ {0.02,0.05,0.1}; λ ∈ {1,4} | P1, P3 |
| F2 hue-only | θ ∈ {0,5,10,30,60,90,180}°; ‖u‖ ∈ {0.02,0.05,0.1} | P2 |
| F3 combined | g ∈ {0.8,1.5} × θ ∈ {10,60}°; C_s=0.05 | chord split |
| F4 uniform cast | DC δ ∈ {0.001,0.005,0.01,0.02}; r ∈ {0.5,1,2} | P5 |
| F5 texture masking | texture contrast m ∈ {0,0.01,0.05,0.1}; λ ∈ {0,1,4} | P3, P6 |
| F6 pedestal | smooth C_s ∈ {0.01,0.05,0.1,0.2}; μ ∈ {0,1,4}; C_*=0.05 | pedestal term |
| F7 new/lost chroma | neutral→chromatic and chromatic→neutral, C ∈ {0.02,0.05} | new/lost retained |
| F8 near-neutral | ‖u‖ ∈ {0.005,0.009,0.01,0.011,0.02} around τ_C | reliability policy |

Reference chroma direction is fixed (e.g. Ct-axis) unless a family sweeps it. Each stimulus records
its family, parameters, background kind, config version, and comparison mode.

## 4. Generation mechanics (invertible ICtCp)

Forward (port `ictcp_descriptor`): RGB → LMS (BT.2100 matrix) → `pq` (ST.2084 encode) → (Ct,Cp) via
`(6610,−13613,7003)/4096` and `(17933,−17390,−543)/4096`; I row `(2048,2048,0)/4096`.

Inverse (synth tool): given (I, Ct, Cp),
1. PQ-LMS = M_ictcp⁻¹ · (I,Ct,Cp), with M_ictcp rows `(2048,2048,0),(6610,−13613,7003),(17933,−17390,−543)` /4096.
2. PQ decode each component: `v→ y=((v^(32/2523)−3424/4096)/(2413/128−(2392/128)·v^(32/2523)))`, `L=10000·y^(16384/2610)`.
3. RGB = M_lms⁻¹ · LMS (inverse BT.2100 matrix).

Perturbations: gain `v=g·u`; rotation `v=rot(θ)u`; combined `v=g·rot(θ)u`; DC `v=u+δ`; all at fixed I.
Clamp RGB to [0, peak]. Because clamping makes the requested gain ≠ the realized change, **label each
stimulus by its measured realized perturbation**, not the requested parameter: compute the actual mean
radial growth and hue chord from the scored RGB pairs (via `ictcp_descriptor`), plus the realized gain
ratio mean(‖v‖/‖u‖) over pixels with ‖u‖>τ_C — emitted unavailable when none exist (e.g. F7 neutral
reference), with reliable-pixel coverage reported; absolute fields (radial, chord) stay defined at neutral.
Record the clamping fraction. Detector prediction checks (P3) use the realized magnitude; geometry tests
P1/P2 use exact constructed Chroma2 pairs (no clamping).
Negative pre-clamp RGB is **out-of-gamut**: clamp it to [0, peak] (flagged via the clamping fraction), do
not abort. Reject as unavailable only non-finite RGB or non-positive LMS (invalid transform). Round-trip
check on the pre-clamp inverse: forward(inverse(I,Ct,Cp)) must reproduce (Ct,Cp) to ≤1e-9 before a
stimulus is admitted; realized labels measure the post-clamp change.

## 5. Prediction tests (frozen pass criteria)

Geometry tests use the port helpers (`radial_growth`, `hue_chord`) on constructed Chroma2 pairs — exact,
no RGB. Detector tests use `evaluate_critic` on the scored stimuli. Tolerances are frozen below.

| test | claim | procedure | pass criterion |
|---|---|---|---|
| P1 gain⇒no hue | `hue_gain_separation` | v=g·u, g≥0, ‖u‖∈grid | hue_chord ≤ 1e-9·‖u‖ AND radial_growth=(g−1)‖u‖ (rel 1e-9) |
| P2 rotation⇒no radial | `hue_rotation_separation` | v=rot(θ)u | \|radial_growth\| ≤ 1e-9·‖u‖ AND hue_chord=√(2−2cosθ)·‖u‖ (rel 1e-9) |
| P3 masking asymptote | `multiplicative_saturation_limit` | F1/F5 **textured**, λ=4, g sweep, rising C_s | E→\|g−1\|/√λ within 10% at highest C_s; g=2,λ=4 gives E<0.5 |
| P4 reference independence | `frozen_reference_denominator` | fixed textured ref; same delta field at two magnitudes (δ, 2δ), uniform scale preserves channel mix + argmax | attenuation peak_masked/peak_unmasked invariant across magnitudes (rel 1e-6); drift ⇒ candidate chroma leaked into mask |
| P5 uniform cast | `validated_uniform_coarse_detection` | F4 uniform δ>0, r>0 | masked_response_peak > 0 (coarse path detects a cast a bandpass bank misses) |
| P6 no amplification | `reference_mask_no_amplification` | same ref/cand, λ=1 vs λ=0 | peak(λ=1) ≤ peak(λ=0) (rel 1e-9), across F1/F5 |

P3 note: the asymptote requires texture (bandpass reference energy m²∝C_s²). On **smooth** backgrounds
m²≈0 and E grows ~linearly with C_s (no saturation) — report that contrast, do not call it a P3 failure.

## 6. Outputs and acceptance

- `cmake-build-director/chroma-synth/stimuli.jsonl`: one record per stimulus — id, family, requested
  parameters, background, config version, mode, clamping fraction, a **realized** block (measured mean
  radial growth, hue chord, realized gain ratio from the scored pairs), and the full global evidence
  vector (visibility mean/peak/exceedance/status, radial signed/positive/log, hue chord/angle/absolute,
  populations, coverage). Skin recorded unavailable.
- `cmake-build-director/chroma-synth/predictions.json`: P1–P6 pass/mismatch with measured values,
  tolerances, and the stimuli used. Mismatch = finding.
- Acceptance: all families generated and scored with finite outputs and preserved unavailable
  semantics; round-trip ≤1e-9; P1–P6 report produced; config serialized. No observer/preference claim.

## 7. Out of scope (separate residuals)

Observer 2AFC detection + preference calibration (needs raters); numerical K₂ enclosure, LUT cell
evidence, native IEEE-754 conformance (`CHROMA_CRITIC_REPORT.md` §13.1). Preference promotion to a
verdict is a separate, explicit decision after independent-scene calibration.