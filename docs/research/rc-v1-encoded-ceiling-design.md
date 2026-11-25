# Encoded ceiling repair: candidate design, not a frozen contract

The measured native float cap does not survive4:2:0 reconstruction. At H1000 the natural calibration
window produced a decoded channel above2000nits. A15% internal-ceiling margin that worked on the
face fixture is not a justified general rule. This problem must be resolved outside learned model
authority before phase3; training on invalid files would encode a renderer defect into labels.

## Preserve the existing formation

Do not add an exposure/onset control or replace v4. Keep the original source budget, tone, PTW,
allocation and protections. The encoding boundary owns its reconstruction constraint and reports
any additional headroom/chroma limitation separately from the requested intent.

## Alternatives to evaluate

1. **Internal-ceiling margin:** easy to reuse, but changes JD4/PTW/allocation and can flatten earlier.
   Current evidence already rejects treating the face-derived15% margin as a supported policy.
   The full natural characterization is retained, not used to silently redefine H.
2. **Output-only encoder-aware spatial ray guard:** preserve each adjusted pixel's chromaticity and
   only reduce pixels responsible for decoded overshoot, using the actual native downsample and
   declared decoder reconstruction footprint. Existing maths `peak_guard.py` is conceptual evidence,
   not the native model: its2x2 box/nearest filtering and finite scan are not the actual codec path.
3. **Encoder-aware chroma feasibility guard:** keep luminance where possible, attenuate chroma only
   where mixed-neighbour reconstruction leaves the permitted RGB cube, then reserve a measured
   luma-code margin for quantization/compression. This is an encoding constraint, not PTW or a change
   of selected chroma/PTW strength. It needs explicit chroma/hue/structure-loss measurement; no
   global desaturation may be silently called preservation.
4. **Post-encode validation only:** fails closed and prevents an invalid delivery, but does not by
   itself provide a usable conversion or meet the RC rendering goal. A model must not claim success
   merely because the validator rejected its output.

A bounded render/encode/decode search can characterize feasible guard parameters, but it is not an
acceptable hidden runtime retry loop without measured cost and reproducibility.4:4:4 or a narrower
public H domain is not silently substituted for the requested4:2:0 qualification.

## Required evidence before selecting a repair

- Exact native PQ quantization, Y'CbCr coefficients, downsampling footprint and decoder chroma siting;
  neutral code controls plus saturated-edge/chroma impulse controls, with no masking by resized luma.
- All-frame decoded RGB and Y caps on binding H500/1000/2000 fixtures and natural windows; metadata
  separately. A simplified filter proof is not a proof of lossy encoder output.
- Highlight/local-contrast preservation, source-fixed colour support, hue validity, area affected,
  shadow/midtone/diffuse drift and temporal stability at matched requested controls.
- Guard outside model authority, requested/effective constraint reporting and explicit rejection if
  encoding cannot meet the supported cap/structure contract. No calibrated tolerance invented to
  absorb a known overshoot.
- Cost/memory in the actual standalone chain. Natural4K decode requires a declared resource envelope;
  quota-limited diagnostic timings are not a throughput qualification result.

No repair in this document is implemented or selected by its existence. The approved RC-v1 remains
blocked at the numerical-contract gate until one passes the bounded evidence protocol.

## Native probe, not renderer integration

`rc_guard_probe` now exercises an isolated PQ/BT.2020 reconstruction variant of the existing native
Lanczos resampler plus a bounded25x25-minimum ray guard. The legacy SDR variant remains unchanged;
the retained calibration renderer binary is not rebuilt or relabelled. Eight GPU correction steps
at an explicit800nit model target are a characterization candidate for H1000, not a chosen public
margin or quality promise. Production uses horizontal/vertical chroma position128; comparisons
must use matching decoder siting and actual encoded pixels.

At the matched production position128, the approximate reconstruction had mean0.01190/max1.25114
ten-bit PQ-code error on one captured frame, failing the predeclared max1 approximation gate. The
center-signalled target600 comparison is not a production-left result: production output signals
left (`chroma_sample_loc_type=0`) and must be measured at left. At left, target600 reached1038.189
nits max channel and840.928nits max Y over all53 frames. A center-signalled/center-decoded983.240
result is diagnostic only. The combined chroma-attenuated700/0.25 run held left output to953.166
nits max channel and953.166nits max Y with2.254nits mean loss, but is still an unqualified candidate.

The native reconstruction comparison gate is mean<=0.1 and max<=1 ten-bit PQ code for this probe.
This approximation gate is not an allowed H overshoot. Failure rejects the approximate model as a
safety basis; it must not be hidden by increasing the headroom until a single frame happens to pass.

## Encoding-boundary correction — 2026-11-17

The previous position128 wording conflated source-input siting with output reconstruction. The
legacy packer's nominal horizontal lattice is `2i+0.5`, while production signals left/type0.
The guard must reconstruct the output at hpos0/vpos128, independently of source decoding.
Reanalysis of retained arrays in float64 found maximum error0.109283 PQ code for hpos0 and
1.252736 for hpos128, with the latter at x4. Both interior maxima were below0.053. The production-left
captured-frame approximation therefore passes the existing gate; the centered border failure is
preserved, not generalized to a failure of the left approximation. Native boundary support includes
a negative-index Lanczos tap that FFmpeg's truncating support-start rule can omit. No shared SDR
filter or tolerance was changed to conceal that diagnostic discrepancy.

The historical700/0.25 candidate is rejected as preservation evidence. Its guard applied
`f*(Y+0.25*f*(RGB-Y))` eight times, including where `f=1`: unscaled chroma was multiplied by
`0.25^8=1/65536` globally. Even attenuation1 added an unintended extra chroma factor f in
corrected regions. Its recorded pixel maxima remain observations, not a qualified local guard.
The corrected probe uses retention `1-(1-attenuation)*(1-f)`, giving identity outside intervention
and a true RGB ray when attenuation1. This is a candidate repair, not a selected chroma policy.

An isolated `rc_pq_p010_left` packing profile moves only the horizontal analysis kernel to `2i`;
vertical chroma remains at `2j+0.5`. The cubic kernel's normalized half-scale samples are
`[-3/80,0,23/80,1/2,23/80,0,-3/80,0]`. The legacy `sa_pq_p010` profile and production renderer
remain unchanged. Guard/pack probes use the corrected profile; new campaign directories and binary
identities distinguish it from retained measurements. Float v4 formation and user controls do not change.

Historical `quality.json` luminance and temporal fields are invalid: they weighted PQ-encoded RGB
without ST2084 decoding and labelled the result nits. PQ-code differences remain code-domain
observations. The repaired checker writes `quality-linear-v2.json`, decodes to linear BT.2020 nits,
reports chroma retention and neutralized support, and rejects partial streams or failed decoders.
Its temporal residual is not motion-compensated and is not a temporal-visibility qualification.

The reference CLI is Gyan FFmpeg8.0/libswscale9.1.100; the native SDK is pinned8.1.3. New protocols
record executable hashes and decoder version rather than treating those builds as interchangeable.
Neither these repairs nor the captured-frame approximation pass closes Gate2.

The Release diagnostic probes built successfully with serial bounded generation. `rc_guard_quality`
passed its three regression cases: physical-nits regions/temporal deltas, neutralized-colour support,
and partial-stream rejection. The native regression passed feasible-colour identity after eight
attenuation0.25 steps, attenuation1 RGB-ray preservation, intervention locality and the left-packed
chroma impulse centroid. Saturated-edge/border reconstruction passed the unchanged approximation
gate at H500/1000/2000: mean errors0.004863/0.005040/0.005476 and maxima0.173257/0.188790/0.204682
ten-bit PQ codes. Evidence: `phase2/encode-repair-regression.json` and its log. The first cold run
hit its180-second process deadline after H1000; the complete run passed with a360-second bound in
8.17seconds. These process times include setup/cache effects and are not throughput measurements.

Retained codec-attribution logs reveal another confound: the raw P010 input declared no matrix,
while the output requested BT.2020. FFmpeg inserted `auto_scale_0` from `csp:unknown` to
`csp:bt2020nc` before both NVENC and FFV1. Both controls changed exactly2,228,196 samples with
maximum error12, so those results do not isolate codec loss or prove NVENC's lossless mode is
non-bit-exact. Production native frames already carry BT.2020/PQ/limited metadata. Raw diagnostic
encoding must declare that same input colour contract before `-i`, not only on output.

The first corrected-left campaign was cancelled after this discovery; its undeclared-input
encodings are not qualification evidence. Its completed native stage capture and guard output
remain available for identity-checked reuse. The repair keeps target970/attenuation1 unchanged;
new declared-input results must use a new directory. No cap failure is relabelled as a pass.

The corrected declared-input control passed on the unchanged retained P010 frame: explicit NVENC
lossless/constqp0 and the FFV1 observer both returned identical native ten-bit Y/Cb/Cr samples,
zero changed samples and zero maximum code error. Evidence: `phase2/minecraft/codec-declared-input/`
and `phase2/codec-declared-input.log`. This repairs the isolation experiment; it does not select
lossless encoding or qualify the production CQ16 ceiling. Earlier12-code errors are attributable
to the diagnostic conversion path, not evidence of loss in either corrected lossless codec.

Verbose declared-input logs confirm NVENC no longer inserts a P010-to-P010 automatic conversion.
The FFV1 observer performs only the required P010-to-planar420 layout conversion with BT.2020/TV
on both sides; its native samples are identical. Input declarations were propagated to the
single-frame roundtrip, clip/domain campaigns and lossless control; output colour flags remain.

The clip report now measures the no-guard corrected-left baseline's decoded channel/Y maxima at
the same hpos0/vpos128 as the guarded stream. Baseline bounds are separate from guarded `caps_hold`;
a passing guarded result alone cannot establish that a guard was needed. Quality schema3 adds
source-fixed PQ detail-correlation gain and flat-region residual RMS per frame and their extrema.
Four quality regressions pass, including loss of real texture and injection of texture into flat
regions. These are structure diagnostics, not perceptual thresholds or a completed preservation gate.

The declared-input recovery encoded all53 retained guarded frames, but still used the CLI's
default2Mbit/s bitrate. Explicit-left decode reached1637.664nits versus native model max974.725.
Uncompressed first/last frames measured970.062nits versus model969.935/969.810; native-plane codec
errors over the sequence reached90Y/48Cb/68Cr codes. The recovery log confirms no automatic
P010-to-P010 colour conversion, so that stage is no longer the confound.

`gpu_main.cpp` explicitly sets `encoder->bit_rate=0`; diagnostic CQ16 commands omitted the
equivalent `-b:v 0`. They now declare it without changing target970, attenuation1 or source pixels.
The same-CLI correction isolates bitrate before comparing the pinned native8.1.3 implementation.
CLI8.0 and native8.1.3 remain separate identities; neither nominal CQ16 nor similar option names
establish exact wrapper/preset/timestamp parity. Native baseline recovery completed directly under
the same2GiB envelope in8.77seconds after the Python-parent attempt hit900seconds at startup. The
timeout cause is not established, and neither run is a resource-qualification measurement.

The same-CLI zero-bitrate comparison completed all53 frames. It retained the same measured peaks:
guarded explicit-left1637.664nits channel/1410.460nits Y; automatic1676.296/1410.430. The matched
unguarded corrected-left baseline measured2120.448nits channel/1534.860nits Y. Thus `-b:v 0` repairs
the profile declaration but did not resolve this cap failure; omission of that flag is not established
as its cause. Input provenance was independently checked: guarded P010 SHA2563072b436…240bf and
native rows27c2c3d0…80df6 match both recovery and attribution receipts. Raw Y-prime codes span64–719;
those nonlinear codes are not linear Y nits. Keep the actual encoded `caps_hold:false` observation.

Quality schema3 on that matched baseline/guard pair recorded PQ MAE4.82118codes, detail-correlation
gain0.941382–0.970483, maximum flat-region residual1.59308PQ codes, mean chroma-radius ratio0.998843
and maximum uncompensated temporal residual step3.59350nits. These are diagnostic tradeoffs, not
approved preservation tolerances. Evidence: `phase2/minecraft/encode-repair-cq16-v4/`.

The next bounded attribution keeps the guarded P010 unchanged and the Gyan8.0 reference decoder
fixed, but uses the repository's pinned BtbN8.1.3 encoder. Compare its production-like CQ16/bitrate0
path with a separately labelled lossless control, including all-frame native-sample identity for
lossless. This does not select a revised delivery profile or change the production renderer.

Pinned SDK encoder attribution completed: BtbN8.1.3 CQ16/bitrate0 produced the same decoded maxima
as Gyan8.0. Changing encoder build did not explain the failure. The separately labelled SDK
lossless/constqp0 control preserved every native Y/Cb/Cr sample across53 frames, with zero changed
samples and zero maximum code error. Explicit-left reconstruction then measured974.846nits maximum
channel and963.352nits maximum Y. Its file is78,389,148bytes versus2,906,995bytes for CQ16 on the
same guarded stream. This is a measured feasibility/control result, not a selected codec or cost gate.

The default-unsited `scale` check reached1178.406nits channel/963.587nits Y even for the bit-exact
lossless stream. Both Gyan8.0 and pinned SDK8.1.3 decoder checks returned those same results. The
SDK neutral control independently confirmed the retained/65280 convention (white940→65283).
On the first lossless frame, default-unsited reconstruction was byte-identical to explicit
hpos128/vpos128, not to signalled-left hpos0/vpos128: automatic/center1108.109nits versus
left970.062nits. This establishes that this specific scale path's automatic mode is not a faithful
left-siting observer. It does not authorize dropping the compatibility result or promise how all
players reconstruct chroma. Evidence: `phase2/minecraft/encode-repair-sdk/` and
`phase2/sdk-decode-control/`; no files were remuxed to relabel the old samples.

Before selecting any delivery revision, separate a normative explicitly positioned decoder from
default-player compatibility. A strict cap cannot be inferred for arbitrary reconstruction filters
from a float bound or signalled location alone. CQ16 still fails even the explicit-left normative
check; lossless+explicit-left is only a candidate profile requiring review, full-domain/clip coverage,
preservation and resource qualification. No automatic fallback, H reduction or teacher/model change.

## Approved reference-delivery direction — 2026-11-17

The user selected `lossless_reference` in the delivery-scope review on2026-11-17: qualify the first
standalone RC against an explicitly named lossless Main10 4:2:0 reference-delivery profile, with
corrected-left packing and a pinned explicitly left-positioned decoder. The measured storage cost
is accepted for further qualification, not as a final resource pass. Production CQ16 remains unchanged
and unqualified for the hard decoded cap; this RC is not qualified for arbitrary-player reconstruction.

The matched lossless window provides a reason to investigate this profile rather than another
fixed luminance/chroma-margin sweep. Across53frames, baseline decoded maxima were1506.813nits
channel/1046.540nits Y; guarded maxima974.846/963.352. All coded Y/Cb/Cr samples were bit-exact.
Mean native luminance loss0.186503nits, decoded loss0.190214nits, native affected area1.008–2.610%
and minimum ray scale0.643834. Decoded PQ MAE0.142083codes, detail-correlation gain0.998792–0.999763,
maximum flat-region residual0.597057PQ codes, mean chroma-radius ratio0.999998 and maximum
uncompensated temporal residual step0.290546nits. These do not prove invisibility, stable full clips,
or acceptable worst-highlight loss. Evidence: `encode-repair-sdk/lossless-comparison.json` and
`lossless-quality-linear-v3.json` under phase2/minecraft.

Storage on the same guarded window is78,389,148bytes lossless versus2,906,995bytes CQ16, a26.97x
increase. Full-clip throughput, memory and storage costs remain unqualified. Lossless here describes
the coded P010 samples, not a reversible RGB-to4:2:0 conversion or an unchanged guarded HDR image.

Pin the following versioned candidate profile before expanded measurements:
- `packing_profile`: corrected-left BT.2020 NCL/PQ/limited P010; horizontal2i, vertical2j+0.5.
- `encoding_profile`: pinned SDK NVENC p7/Main10/lossless/constqp0/bitrate0/bf0, with explicit input
  and output colour declarations; native integration must match those bytes/settings and timestamps.
- `decoder_contract`: named executable/library identity, Lanczos/accurate_rnd/full_chroma_int/bitexact,
  explicit hpos0/vpos128, GBR16 plane order and calibrated/65280 normalization followed by ST2084.
- `guard_profile`: outside model authority; ray-only correction, explicit intervention reporting.
  Current target0.97H/eight steps/radius12 remains a calibration candidate, not a universal guarantee.
- `validation`: all-frame finite/nonnegative channel/Y bounds under the named decoder, encoded-plane
  identity, HDR signalling, actual source/PTS coverage, preservation and lifecycle/resource gates.
  Automatic-unsited/alternative-player results are retained as compatibility failures, not discarded.

H500–2000, numerical preservation tolerances, temporal operating-point law, resources and default
qualification remain open. No teacher selection/generation/training until the revised Gate2 evidence
passes and is reviewed. Full-title and independent-source evaluation must not reuse this window as
unseen qualification. A1,000-nit success on53frames does not establish the full ceiling domain.

The unselected alternative was keeping CQ16 mandatory for first-RC qualification. It is now deferred
as a separate delivery-qualification scope, not silently certified by the reference profile. No
margin relaxation, global desaturation or hidden encode retry was approved.

## Native reference-profile evidence

`state_aware_gpu --rc-reference-delivery` implements the opt-in `rc-lossless-left/1` candidate;
the flag requires a source-bound plan. The Release build passed, and the missing-plan rejection
was exercised before source/output access. No-flag rendering retains its existing CQ16 pack/profile.
Final coded sample identity now tests the actual GPU-surface encoder, not just a host-P010 CLI.

| Calibration window | H | Maximum decoded channel | Maximum decoded Y | Mean native guard loss |
|---|---:|---:|---:|---:|
| Face16frames |500|480.540|471.037|0.082629|
| Face16frames |1000|967.203|953.434|0.108970|
| Face16frames |2000|1526.833|1511.050|0|
| Minecraft53frames |500|487.555|481.007|2.100621|
| Minecraft53frames |1000|974.846|963.352|0.186503|
| Minecraft53frames |2000|1939.272|1537.498|0.000056|

All entries are nits. Every encoded native sample matched its P010 dump exactly, frame/PTS counts
matched, and HEVC/Main10/BT.2020/PQ/limited/left tags passed. Evidence is in
`phase2/native-reference-face/` and `phase2/native-reference-minecraft/`. These discrete windows
and ceiling values do not by themselves qualify all clips, intermediate H values or preservation.

Quiet resource characterization completed12 serial runs: one recorded initialization/warm-up
workload and three measured repeats each for legacy, planned CQ16 and planned lossless reference.
The fixed53-frame1920x1036 output workload uses4K NVDEC input. BelowNormal priority, no CPU quota,
2GiB process-tree commit ceiling; three preflight samples<=10% GPU load before each run,1second
apart, with2seconds between completed workloads to avoid attributing their own utilization window
to the next preflight. The first attempt's immediate post-run busy result is retained separately.

| Mode | Median pipeline ms/frame | Repeat range ms/frame | Sampled peak private bytes | Sampled GPU dedicated bytes | Sampled GPU shared bytes |
|---|---:|---|---:|---:|---:|
| Legacy |46.6889|46.3273–47.1040|1561853952|1079599104|170647552|
| Planned CQ16 |54.2710|54.2476–54.5834|1556705280|1064919040|170647552|
| Planned reference |77.8498|77.7215–78.1522|1604157440|1098473472|170647552|

PDH per-process WDDM counters supply dedicated/shared/total-committed samples at100ms; NVML reports
per-process memory unavailable on this machine. These sampled maxima are not exact transient
allocation peaks, and shared GPU/host memory must not be summed as disjoint allocations. Pipeline
timing includes source observations and their evidence I/O, rendering/guard/encoding; process and
mux times are separate in `phase2/resources-reference-v3/measurements.json`. Repeated processes
are not a proof of within-process steady-state for long clips. This freezes the recorded baseline
workload/protocol, not model latency/memory acceptance budgets or a comparison across hardware.
