# Halo/banding decoupling — bounded result

Completed 2026-11-16. Protocol: `loupe-decoupling-protocol.md`; scope: synthetic-damage Amendment 4.
Tool: `tools/state_aware/loupe_decoupling.py`. Complete numeric output:
`cmake-build-director/loupe-decoupling/controls.json` and `report.md`.

**Decision: reject both candidates as complete decoupling fixes.** Both have a useful limited effect,
but fail the predeclared nuisance controls. The control-stage stop rule applies: the 30-shot film
comparison was not entered. No original film scores, injections, converter code, or gate defaults
were changed. Halo/banding remain reported-only.

## Halo: scalar exposure reference adjustment

One median linear-luminance gain is fitted outside the source-fixed halo zone. The original radius-eight
PQ envelope then uses that adjusted reference. All 19 declared controls completed with valid support
(61,440 fitting pixels per control). Identity and all four uniform exposures became zero within
0.001 PQ-code numerical tolerance. All six planted halo controls retained their original p99 exactly
to that tolerance, including either one-sided polarity.

| control | original p99 (PQ codes) | adjusted p99 (PQ codes) |
|---|---:|---:|
| identity | 0.000 | 0.000 |
| uniform exposure 0.5x | 70.864 | 0.000 |
| bipolar overshoot +/-16 | 16.000 | 16.000 |
| shadow-only 0.8x | 15.691 | 10.985 |
| shadow-only 0.6x | 35.001 | 23.179 |
| shadow-only 0.4x | 60.446 | 36.890 |
| shadow-only 0.2x | 99.160 | 64.160 |

**Failure: all four shadow-only controls still respond.** Their spatial edge is unchanged; this
counterexample does not require newly introduced ringing. A scalar gain cannot simultaneously match
the dark plateau multiplied by c and the unchanged bright plateau: it would need to equal c and 1.
The candidate fixes uniform exposure, not the localized luminance changes driving this investigation.
This is not proof that every possible spatial detector fails; it rejects this fixed candidate.

## Banding: fixed CAMBI contrast range 2 -> 5

All 13 declared controls completed. Installed tool: FFmpeg 8.0 full_build-www.gyan.dev. Both explicit
CAMBI `max_log_contrast` values were accepted and produced no-reference and full-reference scores.
The reference no-reference score was measured directly by the reference-identity run; each observed
full-reference frame score agreed with `max(0, output_NR-reference_NR)` within log precision.

Each reference/output was encoded once using the existing RGB-PQ-to-YUV pipeline. Actual encoded
10-bit Y-plane jumps were measured rather than equating RGB PQ steps with Y steps:

| nominal RGB PQ step | encoded Y maximum step | full-ref CAMBI, range 2 | full-ref CAMBI, range 5 |
|---|---:|---:|---:|
| 4 | 4 | 14.028 | 13.926 |
| 8 | 7 | 0.000 | 22.283 |
| 16 | 14 | 0.000 | 23.824 |
| 32 | 28 | 0.000 | 17.819 |

**Partial benefit:** wider range restores positive responses for the three coarser posterization
controls. This demonstrates a contrast-range limitation on this panel; it does not establish the
cause of every original film-level miss. Scores still need not rise monotonically with severity.

**Failure:** six of eight exposure/shadow controls remain positive with range 5 (the same count as
range 2). For example, uniform exposure 0.5x changes full-reference CAMBI from 0.416 to 0.469, and
shadow-only 0.8x changes it from 0.012 to 0.314. The range extension is not luminance decoupling.
Identity full-reference was zero for both ranges despite nonzero intrinsic reference scores.

These positive responses are not certified perceptual false alarms. Encoding can quantize a smooth
ramp, and a hard shadow mask can add a real contour. That is precisely why a known injection family
is not a complete label for every resulting artifact.

## What the study changes

- The old cross-family rates were based on an uncalibrated `>0` convention for meters originally
  declared unthresholded. They must not be read as calibrated human false-alarm probabilities.
- Uniform exposure adjustment and wider CAMBI contrast support are demonstrable diagnostic changes,
  but neither passes the requested separation test. No second design or cutoff search followed.
- A future attempt needs a declared spatial/causal target and authentic or held-out evidence, not
  suppression keyed to synthetic family labels. The previously rejected contour-count gate was not
  resurrected.
- The 92 existing real ratings remain useful for false-alarm/anchor checks; they do not certify these
  new diagnostics. The four existing lint hard flags were not altered by this box.

## Verification and scope

Executed once:

```powershell
& "C:/Users/samha/AppData/Local/Programs/Python/Python313/python.exe" -u -B "C:/converter-project/halide-onnx-scene-director/tools/state_aware/loupe_decoupling.py"
```

The complete CLI finished successfully in 19.09 seconds with scientific rejection of both candidates.
It used synthetic controls on C:, no G: reads, movie renders, CVVDP jobs, or human HDR review. Temporary
media/logs were scoped to the run's temporary directory and removed on normal exit. Full rows and
encoded-step histograms are retained in the output JSON. Current goals and TODOs are consolidated in
[../GOAL.md](../GOAL.md); the RC work was not started as part of this bounded experiment.
