# v4 maths/native parity audit

Audit date: 2026-11-16. Native `scene-director` revision `227d6df`; standalone maths revision
`26c00ee`. The pinned `ext/maths` Python files matched the standalone reference files by SHA-256
(20 files). Skin-LOOK attenuation was disabled (`skin_look=0`, all-ones face mask); the inherited
analytic skin gate/dip and LUT selection still run and are part of the v3/v4 parity comparison.
This is a current-source synthetic audit, not a preference study, full-video qualification,
encoded-output proof or performance benchmark.

## Reproduction

Build `v4_probe` and `v4_temporal_probe` in Release, then run:

```powershell
& 'C:/Users/samha/AppData/Local/Programs/Python/Python313/python.exe' -B tools/state_aware/v4_math_audit.py `
  --probe cmake-build-director/bin/Release/v4_probe.exe `
  --temporal-probe cmake-build-director/bin/Release/v4_temporal_probe.exe `
  --work cmake-build-director/v4-math-audit/repro `
  --output cmake-build-director/v4-math-audit/repro/audit.json `
  --maths C:/converter-project/maths
```

The driver records commands, input hashes, executable hashes and reference-file hashes. It uses
BelowNormal priority. `tools/state_aware/v4_temporal_parity.py` is the focused regression check for
device ShotWhite. It failed on the current implementation (max difference 1.0) and is registered
as disabled until the defect is repaired; it is not a passing gate.

## Static formation parity

The matrix covers four fixtures (`shadow`, `shadow_bright`, `sky_pastel`, `near_white`), looks
1.25 and 1.5, five fix combinations (`none`, `ptw`, `taper`, `sky`, all three), and four settings:
historical 1.1/700/1000, current 1.6/1500/1000, and ceilings 500 and 2000 at 1.6/1500. That is 160
native/reference cases.

| Setting | Max v3 error (nits) | Max v4 error, native white (nits) | Max v4 error, Python white (nits) | Max v4 error (10-bit PQ codes) |
|---|---:|---:|---:|---:|
| historical | 0.000129 | 0.000432 | 0.000562 | 0.001086 |
| current | 0.000397 | 0.001240 | 0.001198 | 0.001324 |
| ceiling 500 | 0.001021 | 0.001062 | 0.001021 | 0.001317 |
| ceiling 2000 | 0.000379 | 0.001240 | 0.001198 | 0.001399 |

All outputs were finite, nonnegative and channel-capped at the requested ceiling. The maximum
budget error was `3.65e-5` nits; maximum scene-white component error was `2.05e-7`. Across the 64
PTW cases, maximum premap RGB error was `2.63e-6`, handoff error `2.17e-5`, and original-source sky
membership error `7.95e-6`. These are absolute parity results on the stated fixtures, not a
pass/fail against a registered tolerance: the earlier port-3 budget (6.2e-4 nits) was set at
1.1/700 and is not transferable to the 1.6/1500 current setting. The 2000-nit row does not
exercise a binding ceiling: with `amp_max=1500`
and normalized SDR input, the largest observed channel is 826.3 nits. It repeats the current
amplitude/budget setting with a looser cap; the 500-nit row is the binding-ceiling case.

The implemented non-skin equations agree with the reference:

- Tone/amplitude: `T=min(P,y(203+A y^4))`, with `A` solved from the frame mean/fifth moment and
  capped by `AMP_MAX-203` (`sa_formation_v4.cpp:33-62`; `sa_budget.cpp:21-36`).
- PTW strength: `k=clip(0.25+2(look-1.25),0,1)` (`sa_ptw.cpp:682`;
  `near_white_options.py:31-32`). The premap implements the confidence-dependent fade, cast gate,
  SkyFix, original-source sky priority, six-step feasible chroma solve and request handoff
  (`sa_ptw.cpp:709-819`; `path_to_white.py:467-506`).
- Shadow taper: above look 1.25, interpolate between the reference-look request and the requested
  request over output target luminance 2–20 nits (`sa_formation_v4.cpp:163-180`;
  `shadow_taper.py:23-33`).
- Sky/pastel protection: original-source membership scales the request increment by `1-0.6p`
  (`sa_formation_v4.cpp:184-198`; `sky_pastel_protect.py:1-13`). With PTW enabled, membership is
  carried in premap channel 4 rather than recomputed from the premap.
- Projection: per-pixel channel ceiling plus a common frame-mean scale
  (`sa_project.cpp:22-53`).

`--v4-fixes none` is not bitwise v3 in this audit: 20/32 cases match exactly and 12 differ, all at
look 1.5. The largest native-v4-minus-native-v3 difference is `3.05e-5` nits; changed pixels are
0.7–1.4% of the affected fixtures. The disabled path still evaluates the extra reference-look
request and float32 expression graph, so compiler/scheduling differences remain. Treat `none` as
numerically close on these fixtures, not as a byte-identical v3 compatibility mode. Use order
`D>J>F` when exact v3 selection is required.

## Temporal and cut findings

The seven-frame synthetic white sequence exposes a real device-state bug:

| Frame | Condition | Max device-vs-reference error |
|---:|---|---:|
| 0 | initial cut | `2.94e-8` |
| 1 | same shot, changed white | 0.005411 |
| 2 | same shot, repeated white | 0.010796 |
| 3 | fallback/black frame | 0.9999998 |
| 4 | recovery after fallback | 0.150000 |
| 5 | cut to cool white | `7.87e-8` |
| 6 | cut to black | 1.000000 |

CPU `ShotWhite` matches Python within `5.26e-8`. The device generator has inverted hold polarity:
`sa_ptw.cpp:459` sets `doHold=1` for a valid estimate and `doHold=0` for fallback. Consequently
frames 1–2 keep frame 0's log-LMS/confidence/log-Y state (only the frame counter advances), while
fallback frame 3 runs the EMA toward equal-LMS {1,1,1}/Y=1 and drops confidence to 0.85. Frame 4 then starts
from that corrupted state. `useHeld` is a Halide select and does emit held white within a shot;
the earlier interpretation that it was a C++ condition was wrong.

A related contract defect remains: `sa_ptw.cpp:502-506`
emits confidence/Y = 0 on fallback, while CPU/Python ShotWhite returns the held confidence/Y
within a shot and Y = 1 at a shot-start fallback (`shot_white.cpp:29-69`;
`path_to_white.py:306-340`). This explains frames 3/6 and contributes to the recovery error at
frame 4. The device path also has no flash input/hold policy; the reference has an explicit flash
hold, with cut taking priority.

The cut probe expected histogram bins 12/19/51 for gray levels 0.2/0.3/0.8, but all three frames
put their mass in bin 0. The cause is `sa_cutdetect.cpp:26`: `cast<int>(lum) * 64` truncates
normalized luma before scaling. The histogram total-variation score is therefore degenerate for
ordinary linear-light content; only the separate `3*mean|grid delta|` score can fire. Native
`sa_scene_white` resets when `max(cut[0],cut[1]) > 0.45` (`sa_ptw.cpp:455-456`), while the maths
documentation describes histogram total variation >0.35 with a three-frame return/flash policy.
That policy is not implemented. Earlier port evidence also warned that the 0.45 threshold was
validated on gamma-encoded data while the current detector runs on linear BT.2020. Cut semantics
need a frozen, tested contract before temporal supervision.

The projection probe passes at ceilings 500/1000/2000: mean luminance equals the requested budget
to float precision and the maximum channel remains below the ceiling. This does not prove encoded
4:2:0 reconstruction stays below the ceiling; the maths peak-guard reference models overshoot after
PQ/chroma subsampling and is not ported.

## Latest maths status

| Maths direction | Native status |
|---|---|
| #24 shadow taper | Implemented, runtime toggle |
| #25 PTW + look-dependent strength | Implemented, runtime toggle; device ShotWhite defects above |
| #28 sky/pastel protection | Implemented, runtime toggle |
| #27 gamut-occupancy look | Explicitly disabled in maths; identity, not a port candidate |
| #30 shot-stable amplitude | Research reference only; causal 2%/frame rise and offline shot-min variants |
| Encoded peak/budget guard | Research reference only; actual encoder/chroma-siting model still needed |
| Skin-LOOK / face mask | Implemented separately; excluded from this parity audit |

## Existing controls and coupling

| Primitive | Current native surface | Meaning/coupling |
|---|---|---|
| `look` | GPU/stream/probe; default 1.25 | Chroma request; also sets PTW strength, enables taper above 1.25, and changes hue-hold/allocation. Interior allocation preserves Y; clamping/projection can move it |
| `budget_factor` | Named suffix; CLI default 1.6, generator default 1.1 | Budget is `factor*203*mean(source Y)`; `factor-1` equals FPL `brightnessBudget` at reference white 203 |
| `amp_max` | GPU/stream/probe; CLI default 1500, generator default 700 | Neutral endpoint cap `203+A`; equals FPL `neutralWhiteNits`. For normalized SDR it caps achievable tone, but budget may bind first; not an eligibility-aware highlight request |
| `display_peak` | Named suffix; default 1000 | Legacy name for the native output ceiling; formation and projection clamp to it. Native does not enforce FPL's `amp_max <= peak` rule |
| `v4_fixes` | Comma list; default all | Substring parsing, not a validated enum set; unknown tokens are silently ignored |
| `white` | `shot`/`frame` | Shot state vs current-frame white; device shot path currently fails parity |
| `gain`, `emult`, `deband_floor` | Existing detail/deband controls | Change the source presented to formation; not independent of highlight/chroma outcomes |
| `skin_look`, face controls | Existing native controls | Out of scope here; GPU defaults skin-LOOK on, stream/probe default off |

Validation is uneven. `budget_factor`, `amp_max` and `display_peak` use shared finite/range checks
in `budget_controls.h`; GPU validates skin/face controls, but stream accepts any finite
`--skin-look` and the generator clamps it. `look`, `gain` and `deband_floor` lack finite/range
validation at the native CLI. `v4_fixes` uses substring matching, so unknown tokens are ignored and
`noptw` enables PTW. The `cut` buffer is uninitialized in frame-white mode and `v4_probe`; the
frame-white generator ignores it, but that is an implicit contract rather than validated input.
These are implementation bounds, not an approved RC input domain.

The original FPL public v3 contract is not a drop-in RC contract. It exposes three look presets
(1.15/1.25/1.30), `brightnessBudget` as added mean relative to baseline (default 0.10),
`neutralWhiteNits` (default 700), hue-hold softness, white protect and PTW strength. At the native
203-nit reference, `budget_factor-1` and `brightnessBudget` are algebraically the same quantity,
and `amp_max` and `neutralWhiteNits` are the same endpoint cap; their defaults and validation still
differ. FPL requires the endpoint to lie between reference white and target peak; native defaults
1500/1000 violate that rule and rely on the output clamp. FPL white protect and PTW are mutually
exclusive; native v4 uses PTW when enabled and derives its strength from look. FPL also has a
scene-adaptive skin strength tracker and cut easing that the native non-skin-LOOK path does not
reproduce. Private FPL fields `dipDepth`, `outsideFloor`, `amplitudeScale` and
`naturalColorReserved` are validated but not passed to the kernel; they are not usable controls.

## Coverage limits

- The static fixtures are small synthetic images, not real scenes or motion. The white estimates
  do not cover high confidence: `near_white` has confidence about 0.274, `sky_pastel` about 0.0016,
  and the shadow fixtures fall back to D65. Full-confidence adaptation, fixed-width fade and
  SkyBand narrowing therefore lack numerical coverage here.
- The `sky`-only rows run the inline no-PTW gate (`ptw=false`), whose chroma/luma/sector edges
  match `sky_pastel_weight` (the `1/0.18` inverse span gives the 0.12–0.30 band); max error there
  is 1.02e-3 nits.
- The audit disables skin-LOOK attenuation, not the inherited analytic skin gate. GPU shipping
  defaults enable skin-LOOK at 0.86, so its default output is not the audited `none`/v3 request.
- The temporal probe covers seven white states, three uniform cut frames and three projection
  ceilings. It does not cover real cuts, flash sequences, histogram-return behavior, encoded
  4:2:0 reconstruction, full-video parity or performance.
- The 2000-nit static setting is a loose-cap repeat, not a binding-ceiling test. The 500-nit
  setting binds; the separate projection probe checks the cap at 500/1000/2000.

## Consequences for RC inputs

- A separate chroma request can map to the existing formation maths, but `look` is coupled to PTW
  strength and hue hold. Conditional tests must hold the highlight policy and ceiling fixed and
  measure luminance drift as well as chroma/hue response.
- `amp_max` is an endpoint cap, not the agreed highlight-expansion intent. It can be inert when the
  budget binds, and it does not define eligibility, midtone/shadow protection or a reference-relative
  target law. No existing knob should be relabelled as that intent without a frozen mapping and
  conditional verification.
- The hard ceiling can reuse the native projection/formation cap analytically outside the model.
  The public supported range, shot-change behavior and post-encoding tolerance remain open; the
  current CLI permits `203 < peak <= 10000`, which is a safety bound, not a calibrated UI range.
  Decide whether the public contract also requires `endpoint <= H`, as FPL does.
- Budget and ceiling are constraints, not hidden functions of the amount sliders. Report when a
  request is limited by either, and preserve highlight structure rather than flattening to pass.
- Temporal state is part of the contract. Fix and test device ShotWhite, fallback/flash and cut
  semantics before generating temporal labels; decide whether amplitude stability is causal or
  offline shot-based. Do not train around the current device bug.
- Encoded peak enforcement needs an actual encoder/chroma-siting model or measured headroom. A
  float-chain cap alone is insufficient evidence for the public hard-ceiling promise.

The input questions were open when this audit was written; the audit itself approved no interface
or target law. The subsequently approved RC controls and remaining calibration/qualification work
are recorded in [GOAL.md](../GOAL.md#2-approved-rc-v1-inputs), the sole current contract authority.
