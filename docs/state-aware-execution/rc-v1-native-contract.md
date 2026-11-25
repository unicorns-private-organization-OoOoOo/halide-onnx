# RC-v1 native evaluation contract

Status: implementation in progress; not a qualified model or production profile. This implements
`docs/GOAL.md` phase 1. The user authorized autonomous execution through successive evidence gates;
review the historical state-aware goal after each phase without replacing the approved v4 design.
Final human HDR readiness review and shipping/default decisions remain separate.

## Profile identity

`rc-native-v1`: SDR BT.709, declared full or limited range, display-referred V^2.4, BT.709-to-BT.2020
linear conversion; exact even crop, aspect-preserving 1920-wide initial qualification; existing
Lanczos-3 quantized resampling, chroma positions 128/128. Original `x0` supplies the mean-light budget
and model features, before D/J/PTW. Reject ambiguous colour metadata in RC mode rather than infer it.
Source manifests bind the file hash, stream, timestamps/time base, crop, dimensions and range/transfer.

D>J>V; deband floor 4; original-source budget factor 1.6; JD4 local cap 3.5. Model operating parameters
are endpoint N in [203,1500] nits and JD4 target strength in [1,1.6]. Endpoint and H remain independent.
Chroma request [1,1.5], independent PTW enable/strength [0,1], shadow/sky switches; H candidate domain
[500,2000] nits, not yet qualified for encoded output. Source-relative expansion amount is [0,1].
At amount zero, N must be 203 and JD4 target is 1 for zero-response qualification. Full-chain source
mapping drift is measured, not assumed absent. The renderer does not infer an endpoint from amount.

Pin skin-LOOK 0.86, native YuNet confidence 0.4, cadence 12 frames, coverage 0.5 and smoothing 0.5.
Retain its current initialization and smoothing semantics. Teacher, analytic baseline and inference
must use identical masks/detector/package/crop mappings; the skin-disabled parity fixtures do not
qualify this profile. No skin preference study is resumed.

## PTW

The generated premap receives explicit strength, not LOOK. Existing standalone entry points accept
`--ptw-strength`; omitting it deliberately resolves the historical LOOK law at the caller so existing
renderer defaults remain unchanged. RC evaluation always supplies the explicit selected strength.
Off chooses the no-PTW formation. On/zero uses identity tint premap while retaining handoff.
Endpoint/JD4 can change the tone-dependent pull/handoff at fixed strength. No premap-invariance test
or formation-only expansion input is introduced. Changing chroma never changes selected strength.

## Temporal sources

Device and CPU white updates accept explicit flash hold. Reset wins over flash/fallback. A valid
frame updates log-LMS/confidence/log-Y; fallback within a shot preserves the state. Shot-start
fallback initializes D65, confidence zero and white Y=1. The returned LMS is normalized to CAT16 Y=1.
The existing alpha 0.15 and returned log-LMS slew 0.005 remain per processed decoded frame.

The corrected native histogram uses FP32 BT.2020 linear Y, `floor(64*Y)` clamped to [0,63],
normalized counts and all ceil(width/16)*ceil(height/16) grid samples. The reference rounds Y to
FP32 before binning so exact neutral bin edges are not shifted by float64 coefficient-sum error.
Diagnostic slot 0 remains histogram L1 in [0,2]; total variation is half that value. Slot 1 remains
three times mean absolute grid change.
Legacy native callers keep their 0.45 score threshold; RC timeline decisions are separately pinned
and tested, not inferred from that legacy threshold. Initial previous grids are explicitly zeroed.

RC evaluation consumes a deterministic source-only analysis timeline with up to three frames of
return lookahead. `rc_timeline` uses histogram TV >0.35; a return to within TV <=0.35 of the pre-jump
histogram within three frames marks intervening frames as flashes rather than a cut. First frame
is a reset; incomplete end-of-window lookahead cannot prove a flash. This is a declared detector
policy, not a guarantee that brief edited shots can always be distinguished from flashes.

Source history and renderer white are separate: post-J white never enters source-only conditioning.
Reconstruct state from a declared shot origin; no arbitrary-seek equivalence claim without processing
preroll. Settings/model/preprocessing changes start a new segment and invalidate incompatible
checkpoints. H is constant per segment. RC rejects missing frame durations and non-increasing PTS.

The previous-frame m1/m5 fields record the actual previous decoded source frame, including a flash.
Only the time-weighted held shot-history integral excludes flash samples. These are distinct model
observations, not aliases of ShotWhite. Flash hold on renderer white preserves its LMS/confidence/Y;
it does not erase the source sequence or fabricate previous-frame source measurements.

## Tensor and plan interfaces

`state_aware/rc_contract.h` defines `sd-rc/1`: intent `[1,7,1,1]`, source features `[1,12,68,120]`,
history `[1,12,1,1]` and two normalized operating outputs. NCHW FP32; native Halide buffers store
W,H,C in contiguous order. Source-only feature cells use integer floor partitions with globally
even sample coordinates and repeat-edge local filters, matching the declared native convention.
Minimum dimensions 240x136 ensure every cell contains a sample. Geometry is recorded, not resized
again to the feature grid. Sobel magnitude is divided by sqrt(32), max-channel/Y multiplied by the
smallest BT.2020 luma coefficient; other channels retain their declared relative units. Black gives
zero channel/Y ratio. Full-frame source moments are separate from tile means. Frame-moment sums
use double accumulation before FP32 output to avoid resolution-dependent sequential-sum drift.

`state_aware_gpu --rc-observe PREFIX` records source features and per-frame JSON diagnostics and
uses independent PTW 0.25 when omitted; it does not alter the legacy no-RC command defaults.
`--rc-plan FILE` additionally binds source SHA-256, exact geometry, time base, frame PTS, constant
intent, cut/flash flags and bounded endpoint/detail controls. Plans start at an explicit reset;
`emit_pts` selects the first output frame after processing all declared preroll. Mismatches reject.
Control arrays are operating-point inputs for native evaluation, not learned candidate weights.

`--rc-dump-every N` optionally captures every Nth processed frame for calibration. Each `.stages`
record is int64 PTS followed by three planar FP32 RGB images: original source x0, post-D/J input
before PTW, and final projected output in nits. Dimensions come from the exact manifest. Cadence
starts at the state origin, including preroll; it does not change rendering or state updates.

Opt-in `--rc-dump-first FRAME --rc-dump-count COUNT` limits capture to the processed-frame interval
`[FRAME, FRAME+COUNT)` without changing the global `--rc-dump-every` cadence. COUNT0 retains the
unbounded default. Negative ranges or a nondefault window without capture cadence reject. Full
preroll/state processing and emitted delivery are unchanged. Release build and a16-frame native
smoke passed: cadence2/window[3,8) captured exactly frames4/6; selected float stages, all state
diagnostics and native P010 bytes matched the unrestricted capture. Evidence:
`phase2/preservation-panel/capture-window-smoke/result.json`.

Face detection uses process-global cadence and smoothed mask history, unlike cut-reset white/history.
A nearest-cut restart is not a substitute for the original face-state preroll. Worst-frame stage
acquisition therefore replays from the original title origin while saving only the declared frames.
The worst-loss acquisition completed from the original title origin through frame2568. Its2569
state/observation records match the retained reference on declared state/control/source fields;
the selected frames2566–2568 reproduce the retained native P010 samples exactly. Prefix source
features also match the original analysis stream. Only those three float records were captured.
Evidence: `phase2/preservation-panel/capture-worst/receipts.json`. This is reconstruction/identity
proof, not preservation approval; native render timing includes required preroll.

Unplanned observation mode is an analysis pass: its source features/histograms are usable, but its
legacy-cut rendered output/history is not a qualified temporal reference. Classify the source-only
histograms with `rc_timeline`, then replay a source-bound plan. Include the required lookahead in
the analysis window even when the requested rendered window ends earlier; never train from the
analysis pass's provisional white/reset decisions.

Plan format is whitespace-delimited, with no optional or ignored trailing fields:

```text
SDRC1 source_sha256 tb_num tb_den crop_x crop_y crop_width crop_height width height emit_pts frame_count
amount chroma ptw_enabled ptw_strength ceiling shadow_enabled sky_enabled
pts cut flash endpoint_normalized detail_normalized
```

Repeat the last row exactly frame_count times. Booleans must be 0 or 1. Intent and output domains
are validated even when amount zero analytically overrides endpoint/detail. A new process always
starts fresh; no implicit checkpoint restoration or silent source/colour interpretation is supported.
Native decoded metadata must declare BT.709 primaries/transfer/matrix and range and remain stable.

The formation kernel exports its actual amplitude, input moments and endpoint/budget binding
decisions directly. Diagnostics also distinguish source support, tone-ceiling limitation,
channel-ceiling contact and measured projection ratio; contact alone does not prove a specific
constraint caused a plateau. The initial 0.001-nit runtime float guard is an implementation check,
not an approved post-encoding or RC-quality tolerance. Final tolerances belong to calibration.

## Opt-in reference delivery

The user approved the lossless-reference direction on2026-11-17. `--rc-reference-delivery` selects
candidate profile `rc-lossless-left/1` and requires a source-bound `--rc-plan` plus RC observations.
Without the flag, the existing CQ16 renderer settings and packer remain unchanged. This profile
does not qualify CQ16 distribution or arbitrary-player chroma reconstruction.

Source preprocessing/formation/state remain `rc-native-v1`. After projection, apply eight bounded
radius12 RGB-ray corrections using a target0.97H and native PQ reconstruction at output hpos0/vpos128.
This fixed candidate has no codec-feedback retries or learned guard authority. Intermediate pack
passes omit HDR metadata reductions; the final output pack alone updates those statistics. Reuse
the existing ping/pong images after formation summaries; allocate reconstruction and temporary P010
planes once per job. Preroll updates source/renderer state but does not execute a delivery guard.

The final pack uses the corrected-left cubic horizontal lattice2i and centered vertical2j+0.5.
NVENC uses the pinned native SDK with p7/Main10/lossless/constqp0/bitrate0/bf0. Encoder, frame and
bitstream colour metadata explicitly declare left, BT.2020 NCL, PQ and limited range. Native rejects
non-finite/negative or over-H modeled reconstruction and float budget/cap failures; independent
encoded validation remains mandatory because approximation checks do not certify the decoded bound.

Frame diagnostics retain pre-guard formation/projection values and add delivery profile, emission,
guard target/steps, post-guard mean/channel/Y maxima, mean luminance loss and reconstructed maxima.
`.stages` retains its pre-encoding projected-output meaning. `--dump-pq` and `--dump-p010` instead
capture the emitted guarded delivery. All-frame decoded native Y/Cb/Cr must match P010 exactly.

The normative observer is the pinned decoder with explicit hpos0/vpos128, Lanczos+accurate_rnd+
full_chroma_int+bitexact, GBR16 normalized by65280 then ST2084 to linear BT.2020 nits. Automatic
unsited reconstruction is not interchangeable: it matched centered decoding in the retained control.
Keep compatibility results separate. Candidate H500–2000 and preservation/temporal/resource gates
remain unqualified until the standalone encoded checks and broader coverage pass.

`tools/state_aware/rc_reference_check.py` runs source-bound calibration windows through the actual
native opt-in path, compares every coded sample with the native P010 dump, checks explicit-left
channel/Y maxima and HDR/chroma-location tags, and records code/decoder/library/source/timeline/plan
identities. Its results are calibration evidence, not model qualification or teacher authorization.

Native smoke evidence: Release build passed. The16-frame face calibration window passed explicit-
left all-frame channel/Y caps, stream colour/location tags and exact coded native-sample identity
at H500/1000/2000. Decoded channel maxima480.540/967.203/1526.833nits; mean native guard loss
0.082629/0.108970/0nits. H2000 is a legitimate loose-cap no-op, not a binding-ceiling test. Evidence:
`phase2/native-reference-face/results.json`. This proves the actual GPU-surface encode path for
that fixture; it does not qualify natural/full-title coverage or resource/preservation budgets.

Reference-check schema2 streams the native P010 dump through a unique local byte pipe into SHA256,
then verifies the decoded P010 byte count and digest. This avoids retaining a full raw title while
preserving all-frame sample identity. The16-frame640x360 pattern passed at H750 with identical
native/decoded digests and577.995nit maximum channel; unconnected-producer cancellation also passed.
The decoded-bound reducer now uses the finite65536-code ST2084 lookup table. It reproduced every
RGB value of the retained1920x1036 fixture exactly; Y differed by at most2.28e-13nits from summation
order. No decoder convention or cap tolerance changed.

Reference-check schema3 separates `--stage render` and `--stage validate`. It persists the native
P010 hash and render receipt before decoding, then checkpoints sample identity and decoded bounds
separately. Resume requires matching source/timeline, renderer, observer and decoder identities,
plus unchanged encoded/plan/observation hashes; cached checks are bound to that encoded artifact.
The16-frame H750 pattern passed split render/validation and cached validation with exact native/
decoded SHA256 and577.995nit maximum decoded channel (`phase2/reference-checkpoint-smoke/`).
The first whole-title attempt rendered all3672frames in397.598s but its combined900s job expired
before saving validation or the native hash. Retain that attempt as incomplete, not a cap failure
or pass. Its native replay uses a declared12GiB disk reservation based on the observed4.5GB coded
file plus spool/features/headroom, then a separate validation deadline; production defaults stay
unchanged. An interrupted render without a hash receipt cannot be silently certified from decode.

Schema4 additionally pins the checker itself and the P010 stream helper, alongside the calibration
helper. Schema3 did not bind those two Python files; its records remain historical evidence, not
silently upgraded provenance. New validation rejects an older/unbound protocol before reading a
cached pass; this rejection was exercised on `reference-checkpoint-smoke`. The in-flight full-title
schema3 validator was not restarted or relabelled. Its pre-fix source snapshot is retained separately
under `native-reference-full-title-r2/`; hashes observed after rendering are not pre-render receipts.
An isolated copy of the16-frame cached fixture passed with matching schema4 identities and rejected
each simulated checker/helper hash change before cache reuse. Only that temporary test copy received
schema4 metadata; it was removed afterward. Historical protocol/results files were not rewritten.

The full-title schema3 validator saved exact native/decoded sample identity for all3672frames
(21,912,145,920bytes), then reached its900s deadline during RGB-bound measurement. No bound pass
was inferred. `rc_reference_bounds.py` reuses that immutable coded artifact and receipt, splitting
decoded bounds into three exact frame-index ranges before the unchanged explicit-left scale filter.
Every range has a code/input/decoder-bound checkpoint; consolidation rejects missing, overlapping
or mismatched coverage. It decodes from frame zero rather than introducing approximate seeks.
The16-frame H750 control split5/5/6frames and exactly reproduced the retained whole-stream RGB/Y
maxima and frame count. The complete3672-frame Minecraft H1000 calibration title then passed three
1224-frame chunks: maximum decoded channel987.393941nits and Y963.700667nits, exact native/decoded
P010 identity and all declared HDR tags. Evidence: `native-reference-full-title-r2/h-1000/bounds-chunks/`.
Inherited schema3 producer-provenance limits remain explicit; the chunk validator pins its own full
code/input/decoder identities. This is calibration coverage, not unseen model qualification.

The probe feature parity gate uses 2e-5 absolute error for normalized channels, 5e-4 for encoded
standard deviation (square-root sensitivity near constant cells), and 2e-6 for source moments.
These are implementation parity checks; they do not qualify natural-scene cut accuracy or model
quality. Native cut timeline and source-history tests cover flashes, sustained changes, explicit
resets, checkpoint copying and invalid inputs; real clip reconstruction is checked separately.

## Evidence policy

Builds: Release, existing Visual Studio 18 2026/Halide 21/CUDA capability 75 configuration, serial
BelowNormal processes. Derived data and logs now live under
`G:/scene-director-artifacts/cmake-build-director/rc-v1/`, accessible through the original
`cmake-build-director` junction. Source/derived G: media I/O remains serial. Preserve all historical
records byte-for-byte, including old absolute paths; the2026-11-17 storage request supersedes C:
derived storage. Each passed check records commands, identities, numerical result, scope and tolerance.
No target generation until state, calibrated law and evaluation protocol gates pass.

Float bounds, encoded/decoded bounds and HDR signalling are separate gates. Package loading must
retain Session exact weight SHA-256 and HXM fingerprint/authentication checks. Invalid sources,
state, tensors or controls fail explicitly; there is no silent substitute controller.
