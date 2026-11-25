# RC-v1 phase 2 calibration gate

Status: **failed/open**. Phase 1 native prerequisites passed. Phase 2 produced bounded mathematical,
interaction and temporal measurements, but did not establish a supported encoded Highlight Ceiling
contract. Phase 3 supervision, teacher selection, target generation and fitting remain blocked.

## Evidence that passed as bounded measurements

- Amount sweep on the pinned reference: zero formation expansion at `N=203`, bounded additive
  expansion response and measured source/midtone/shadow drift. This does not freeze a slider law or
  prove a perceptual response.
- Endpoint/JD4 grid: moving-pattern endpoint values plateau when the budget binds; detail target
  changes measured PQ detail correlation and flat residual energy. No learned-head usefulness claim.
- Independent chroma/PTW/protection fixtures: PTW selected strength remains fixed; Off differs from
  On/zero; shadow protection is inert at LOOK 1.25 and active at 1.5; sky/pastel fixtures exercise
  their switch. No output saturation-multiplier promise.
- Temporal fixture: Shot-min removes the measured background step but has large target shortfall;
  causal 2% recovery keeps the entry step and has smaller but material shortfall. No temporal law
  selected. Flash white remains held.
- Source/profile controls: neutral P010 control supports `/65280`; actual source and state hashes,
  PTS and production-left signalling are recorded. Natural Minecraft uses the recorded 2 GiB NVDEC
  envelope; Hunger Games remains rejected because transfer metadata is absent.

## Historical encoded-cap results — encoder-profile confounds retained

The production output path signals left chroma location. These guard runs used model hpos128 and
left output/decoder measurement, but did not match the native encoder input/profile: raw-input
colour was undeclared, and omission of `-b:v 0` left a2Mbit/s CLI default versus native `bit_rate=0`.
Their maxima/losses are retained observations, not qualification of the actual production encoder.

| Fixed guard target | Max decoded channel | Max decoded Y | Mean luminance loss | Result |
|---:|---:|---:|---:|---|
| 650 | 1088.060 nits | 981.076 nits | 3.074 nits | fail |
| 600 | 1038.189 nits | 840.928 nits | 4.036 nits | fail |
| 550 | 1065.674 nits | 749.693 nits | 5.180 nits | fail |
| 500 | 877.893 nits | 726.325 nits | 6.552 nits | cap holds, materially lossy |

The center-signalled/center-decoded 983.240-nit result is diagnostic only. It is not the production
profile and cannot pass the H gate. The 500-nit point is not an H1000 solution: it affects 10.683–
13.948% of pixels and materially changes the frame. A combined chroma-attenuated 700/0.25 run held
953.166-nit max channel on the same window, but subsequent code attribution rejected it as
preservation evidence: it repeatedly attenuated chroma globally, including uncorrected regions.
At eight steps its unscaled chroma retention is1/65536. Its cap observation is retained; it is not
a viable local-guard candidate. Historical `quality.json` nits/temporal fields also used PQ values
without linearization and are invalid. See the encoding-boundary correction and regression evidence
in [the design record](rc-v1-encoded-ceiling-design.md#encoding-boundary-correction--2026-11-17).

The uncompressed native P010 pack/reconstruction already exceeded 1000 nits on the captured frame,
so the issue is not only lossy inter-frame compression. Lossless Main10 isolation was not byte
identical (maximum decoded P010 code error 12); the current encoder path is not a bit-exact cap
reference. A fixed internal endpoint margin also failed the natural window. A bounded spatial ray
guard reached the cap on one frame, but failed the full natural window at fixed targets 600 and 700.

The historical lossless attribution above was subsequently found confounded by FFmpeg's automatic
unknown-matrix-to-BT.2020 conversion before encoding. With explicit raw-input BT.2020/PQ/limited
declarations, NVENC lossless/constqp0 and FFV1 both reproduced the same retained P010 samples exactly
(zero code error/changed samples). That control does not qualify CQ16, but the12-code result must
not be cited as an isolated codec failure. Corrected-left/declared-input guard evaluation remains
separate from the historical table and does not change production defaults.

## Other unmet phase 2 gates

- Full supported H domain500–2000: native lossless-reference H500/1000/2000 pass on face16/Minecraft53
  windows; intermediate values, expanded clips and preservation remain unqualified.
- CQ16 distribution remains unqualified and outside the approved first-RC reference scope.
- Temporal operating-point law: measured tradeoffs only; not selected. Historical amplitude MAE
  must not be interpreted as pixel-luminance loss; the per-frame recovery rule is not adopted.
- Quiet baseline resource characterization now exists: twelve serial runs with per-process host
  and WDDM GPU observations in `phase2/resources-reference-v3/`. Model acceptance budgets,
  transient allocation peaks and long-clip steady-state are still open.
- Natural title coverage: one declared Minecraft window completed; Hunger Games was rejected for
  missing transfer metadata. This is not a qualification population.
- Startup default and final numerical tolerances: unresolved.

## Decision

Keep the approved controls and v4 maths. Do not generate supervision or train around the cap failure.
The next approved technical work must either produce a reproducible output/encoding guard that passes
full clips at the production left-siting contract with acceptable structure/cost, or propose a revised
supported delivery contract for separate review. It must not silently lower H, relabel the 500-nit
lossy point as H1000, or make the model compensate for an invalid encoder path.

No teacher was selected, no targets were generated, no model was fitted, and no production default,
shipping or application integration decision was made. The historical state-aware goal was reviewed:
joint analytic-stage reasoning and quality-versus-cost remain relevant; its superseded v3/tile-map/order
search does not override the current RC contract.

## Corrected-profile decision boundary — 2026-11-17

Matched lossless explicit-left reconstruction now provides bounded feasibility evidence: all53
frames preserve encoded native samples, with974.846nits maximum channel and963.352nits maximum Y.
The no-guard lossless baseline reaches1506.813/1046.540nits. The measured guard's decoded mean
luminance loss is0.190214nits, native affected area1.008–2.610%, detail correlation0.998792–0.999763
and mean chroma-radius ratio0.999998. These are not frozen preservation/temporal tolerances.

CQ16 still reaches1637.664nits channel/1410.460nits Y with explicit-left reconstruction, unchanged
after bitrate0 declaration and pinned native SDK encoder attribution. Lossless automatic-unsited
scale reaches1178.406nits; its first-frame output exactly matches centered, not left reconstruction.
Lossless storage is26.97x CQ16 on the same guarded window. Neither arbitrary-player compatibility
nor the candidate500–2000nit domain is qualified.

The user selected the [lossless reference-delivery direction](rc-v1-encoded-ceiling-design.md#approved-reference-delivery-direction--2026-11-17)
on2026-11-17: qualify a named lossless420/explicit-left profile for the first standalone RC, with
CQ16 distribution explicitly unqualified and production unchanged. The measured storage tradeoff
is accepted for qualification, not a resource gate pass. Gate2 and downstream gates remain open.
