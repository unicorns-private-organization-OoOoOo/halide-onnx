# Halo/banding decoupling — bounded diagnostic protocol

Frozen 2026-11-16 before running these candidates. Follows synthetic-damage Amendment 4 and
the [archived forward plan](../archive/research/loupe-forward-plan.md). The previous complete 30-shot results have already been inspected.
This is one development attempt, not a new held-out validation or a converter change.

## Scope and stop rule

One candidate per meter, one deterministic control evaluation. Stop a candidate on a broken
prerequisite, missing required support, target-response loss, or failure to separate the declared
nuisance controls. No second formula, threshold sweep, or family-conditioned suppression.
Only a candidate that survives those controls warrants a complete regenerated 30-shot comparison.
A failed control stage is a negative result, not an excuse to omit it or weaken the acceptance rule.
Existing meter implementations, old result JSONs, and regression-gate hard flags stay unchanged.

## Evidence motivating the candidates

- `metrics.halo` measures output excursions beyond the unchanged baseline's local PQ envelope.
  Exposure changes alone can cause excursions. `loupe_damage.flagged` uses `>0`, although
  `loupe-meters-protocol.md` declares halo and CAMBI unthresholded.
- CAMBI full-reference is the mean of per-frame `max(0, S(output)-S(reference))`, not a spatial
  attribution of contours. Its default contrast search ends at four 10-bit luma levels; our frozen
  posterization steps span 4/8/16/32 RGB PQ codes. These are not necessarily the same YUV steps.
  Primary reference: https://github.com/Netflix/vmaf/blob/master/resource/doc/cambi.md
- The existing contour count is excluded (`loupe-lint-v2.md` §2): it failed authentic grain-removal
  checks. The unchanged four lint-anchor rates do not validate either new spatial diagnostic.

## Frozen candidates

### Halo: scalar-exposure-adjusted reference

Estimate one gain as the median output/base **linear luminance** ratio over source-fixed pixels
outside the halo zone with positive baseline luminance. Transport the baseline luminance by that
gain, then run the original radius-eight PQ envelope, frame p99, and maximum-frame aggregation.
No local curve, per-family switch, or new mask. Record support count; absent support is unavailable,
never zero. Identity and uniform unclipped exposure should be zero to numerical tolerance; isolated
halo changes confined to the zone should retain the original response. A scalar cannot generally
represent a masked shadow change, so that is an explicit disqualifying nuisance control.

### Banding: fixed CAMBI contrast range

Keep the existing full-reference computation, PQ EOTF, 10-bit encoding, yuv420p10le metric input,
and temporal averaging, but set `max_log_contrast=5` (32 luma levels). Compare against explicit
`max_log_contrast=2`, not an assumed library default. Record no-reference output and reference
scores as well as their rectified difference. This is a range-coverage candidate, not proof of
exposure invariance. If it still confounds the nuisance controls, reject it as a decoupling fix.

## Deterministic control stage

No G: reads, real titles, model fitting, CVVDP rerun, or user ratings. All panels are synthetic gray
and processed serially at BelowNormal priority. The tool records the installed ffmpeg version and
fails if the selected CAMBI options/score fields are unsupported.

Halo controls use a two-level PQ step (250/550 codes), 128 x 512 pixels, source fixed to baseline
luminance / 203. Radius and masks are the existing meter's. Controls:

- identity;
- uniform linear exposure gains 0.5, 0.8, 1.2, 1.6, without clipping;
- isolated edge-local +/- overshoot of 2, 4, 8, 16 PQ codes, plus one-sided +16 and -16;
- left-side shadow gains 0.8, 0.6, 0.4, 0.2, with no new spatial boundary;
- posterization steps 4, 8, 16, 32 PQ codes.

Use float64; identity/exposure error and target-response difference tolerance are 0.001 PQ codes,
a numerical guard, not a perceptual threshold. Required nuisance specificity: identity, all uniform
exposures, and all four shadow gains remain zero within this tolerance. Target responses must be
preserved within tolerance and positive. Scores and failed cases are reported together.

CAMBI controls use four identical 1920 x 256 RGB PQ frames with a horizontal smooth ramp from
150 to 650 codes. Each reference/output is encoded exactly once with `loupe_structure.encode`;
there is no decode-inject-reencode path. Controls:

- identity;
- uniform linear exposure gains 0.5, 0.8, 1.2, 1.6;
- masked shadow gains 0.8, 0.6, 0.4, 0.2 using the source-fixed mask;
- posterization steps 4, 8, 16, 32 RGB PQ codes.

Decode the encoded first frame's native 10-bit Y plane and record adjacent luma step sizes to
verify the actual RGB-to-YUV path. Record full-reference and no-reference CAMBI for both ranges.
Identity full-reference must be exactly zero. A decoupling candidate must show no positive response
on the eight exposure/shadow controls under the original exploratory positivity convention, retain
positive target responses, and not lose the strongest posterization response relative to range 2.
This is a disqualification screen, not a new perceptual banding threshold. Genuine secondary
artifacts from quantization or a shadow-mask boundary remain a limitation of family-exclusive labels.

## Outputs and interpretation

Tool: `tools/state_aware/loupe_decoupling.py`.
Outputs: `cmake-build-director/loupe-decoupling/{controls.json,report.md}`.
Temporary video/log files are removed when the finite run exits. Original film scores stay intact.
The report records support, every complete control row, acceptance failures, and the no-promotion
boundary. It must distinguish selected pixel/damage levels, encoded contrast, and measured scores.
If a control fails, the film rerun is explicitly not entered; both existing meters remain diagnostics.

## Conditional film comparison (only after controls pass)

Reuse all 30 shots, all 680 family records, and the original CVVDP visibility flags. Generate each
input/reference once from the same pre-encode raw frames; score serially and delete temporary media.
Keep the original results in place and put candidates in a separate experiment directory.
Incomplete coverage is not a verdict. Report only after the whole declared collection is complete.

The exploratory cross-family positive-response rate must be at most 0.10, with zero positive clean
controls. Use the same uncalibrated positivity convention for CAMBI; halo values within 0.001 PQ
codes are numerical zero. Top-level visible-target detection must not fall below the old rate
(halo 23/25; banding 7/16); levels with observations must not decrease by more than 0.05. Missing
visible levels stay unavailable, never zero. Keep title-bootstrap intervals and full per-family
denominators. These criteria decide only whether a diagnostic merits further authentic validation,
not whether it becomes a hard flag. No change to the gate is authorized by this comparison.

## Analytic limitation (known before the control run)

For a two-plateau baseline with luminances A < B, shadow-only scaling produces c*A on the dark side
and B on the bright side, with 0 < c < 1 and the original edge unchanged. Where the radius-eight
window lies entirely on a plateau, the reference envelope collapses to one value. Eliminating the
dark-side excursion requires fitted gain g = c; eliminating the bright-side excursion requires
g = 1. One scalar cannot satisfy both. The control puts enough such pixels in the existing halo
zone for p99 to expose that conflict. A failure here is expected evidence of the candidate's limited
scope, not a reason to modify its estimator after seeing the result.

Likewise, expanding CAMBI's contrast search does not introduce a brightness compensation mechanism.
Its nuisance response must be observed and reported; a nonzero encoded response does not establish
that the original scene contains a visually objectionable contour.
