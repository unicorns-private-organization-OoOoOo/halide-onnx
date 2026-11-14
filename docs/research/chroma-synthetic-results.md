# Chroma critic: synthetic-data results (synth-v1)

Outcome of the frozen protocol `chroma-synthetic-protocol.md`. Model-scored synthetic stimuli + proved
prediction tests P1–P6. **No observer calibration** (2AFC/preference needs raters; deferred). Config is
research/nominal; absolute responses are model units, not JNDs. Tool: `src/chroma_synth.cpp`; data:
`cmake-build-director/chroma-synth/{stimuli.jsonl,predictions.json}`. Library unchanged; critic tests 10/10.

## Generation

- **215 stimuli**: F1=84, F2=42, F3=8, F4=24, F5=24, F6=24, F7=4, F8=5. 64×64 RGB pairs, matched
  ICtCp intensity PQ(20 nit), 1° field, 2-cpd sinusoidal texture; smooth + textured backgrounds.
- Inverse ICtCp round-trip max error **4.93e-14** (guard ≤1e-9). **10 clamped** stimuli (out-of-gamut
  high-gain), flagged; realized labels measured post-clamp.
- Config serialized: `chroma_scale = C_* = 0.05` (the port uses `chroma_scale` as the pedestal scale
  `cstar`, `src/chroma_critic.cpp:240`); band λ=1/μ=0 base, coarse λ=0/μ=0; τ_C=ε_C=0.01; singleton
  profile {L=100, f=2, A=10, ω=0, e=0, φ=90}.
- Realized gain ratio guarded to ‖u‖>τ_C; F7 neutral reference emits `null/no_reliable_pairs`, coverage 0.

## Prediction verdicts

| test | claim | verdict | key measured |
|---|---|---|---|
| P1 gain⇒no hue | `hue_gain_separation` | **pass** | max geometry error 2.78e-17 |
| P2 rotation⇒no radial | `hue_rotation_separation` | **pass** | max geometry error 8.67e-17 |
| P3 masking asymptote | `multiplicative_saturation_limit` | **mismatch** | see diagnosis |
| P4 reference independence | `frozen_reference_denominator` | **pass** | attenuation 0.9031352235902830 vs …32 (δ→2δ invariant) |
| P5 uniform cast | `validated_uniform_coarse_detection` | **pass** | smooth-cast peaks 5.20–113.93, all >0 |
| P6 no amplification | `reference_mask_no_amplification` | **pass** | peak(λ=1) ≤ peak(λ=0) across F1/F5 |

P1/P2 are exact geometry tests on constructed Chroma2 pairs. P4 confirms the mask is reference-only:
scaling the delta field δ→2δ at fixed reference leaves the attenuation ratio invariant to 16 digits.

## P3 diagnosis (mismatch is a finding, not retuned)

Frozen P3 expected the masked peak → |g−1|/√λ at high C_s on texture. Measured (band λ=4):

| stimulus | frozen peak | both paths λ=4 | band-only | target |
|---|---:|---:|---:|---:|
| F1 Cs=.1, g=2 | 684.74 | 684.74 | 14.10 | 0.5 |
| F1 Cs=.1, g=3 | 896.53 | 896.53 | 52.76 | 1.0 |
| F5 m=.1, g=1.2 | 100.39 | 100.39 | 1.29 | 0.1 |

Two independent causes:

1. **Coarse λ texture masking is inert (port limitation).** The peak is `max(e_band, d_coarse)`
   (`src/chroma_critic.cpp:295`), and the coarse path dominates. Enabling coarse λ=4 changes nothing
   (684.74→684.74) because `bg = mean(reference LMS)` (`:189`) while
   `coarse_ref = hcal·mean(reference RGB) − bg` (`:242`). Reference LMS = `hcal·reference RGB`, so by
   linearity `hcal·mean(ref RGB) = mean(ref LMS) = bg`, hence `coarse_ref ≡ 0` (roundoff only). The coarse
   **λ texture** term `λ·(S·coarse_ref)²` is zero for **any** λ (a dead config dimension); only the coarse
   **μ pedestal** term (`ped_coarse`, mean reference chroma) stays active. Coarse *detection* still works
   (P5 passes; `coarse_delta = hcal·(mean_cand − mean_ref)` is nonzero).
2. **The isolated band response also exceeds the asymptote; the cause is not fully isolated.** With
   `disc_radius=1e-60` band isolation: zero-mean texture (amplitude .1) gives g=1.2 **0.370** / g=2 **1.928**
   / g=3 **5.347** vs targets 0.1/0.5/1.0; textured C_s=.1 gives **2.18 / 14.10 / 52.76**. Turning on
   pedestal masking (band μ=1) does **not** restore the asymptote: zero-mean peaks barely move
   (1.928→1.926 at g=2), and textured g=3 attenuates 52.76→24.80 but stays far above 1.0. An unmasked
   DC/pedestal component is therefore **not a sufficient explanation**. The excess is consistent with
   `multiplicative_saturation_limit` requiring a multiplicative change in *mechanism-contrast* units with a
   matching reference mask, whereas the stimuli gain in **ICtCp** (nonlinear PQ→LMS, `c_cand ≠ (g−1)·c_ref`)
   and the band mask uses reference *deviation-from-mean* while the numerator uses the *full* difference
   (`:282–286`). The measurements do not cleanly separate these effects; `ped` also varies spatially
   (textured chroma 0→0.2), not a constant. A theorem-hypothesis/test-construction mismatch, not a proof
   error; a mechanism-contrast-domain test is needed to validate the asymptote itself.

**Implication:** P3 as frozen does not validate the masking asymptote for this port + ICtCp synthesis.
To test it properly would require (a) a fixable coarse-reference construction (the coarse λ texture term
is inert; only μ pedestal acts), and (b) perturbations in mechanism-contrast units, not ICtCp. Follow-ups; the
library was not modified and no frozen verdict was retuned.

## Acceptance

All families generated and scored; outputs finite; unavailable semantics preserved (skin unavailable, F7
gain null); round-trip ≤1e-9; P1–P6 report produced with honest pass/mismatch. The critic remains a
review/ranking signal; promotion to a verdict needs independent-scene observer + preference calibration.

## Out of scope / follow-ups

- Coarse-masking reference construction (currently inert) — library fix, separate decision.
- Mechanism-contrast-domain perturbations to test the masking asymptote under its hypotheses.
- Observer 2AFC detection + preference calibration (needs raters); numerical K₂/LUT/native conformance.