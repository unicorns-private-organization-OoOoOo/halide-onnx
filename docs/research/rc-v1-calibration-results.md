# Calibration interim findings — not a frozen RC contract

This records completed phase2 measurements without promoting an incomplete gate.

## Completed bounded response evidence

Two small synthetic/face sources completed amount sweeps. Three sampled float frames per case
measure actual post-D/J y and formation A. At fixed chroma1.25/PTWOn.25/H1000, the simple analytic
amount candidate `N=203+u*A_reference` (with native budget solve still active) produced maximum
normalized expansion-field absolute errors of about0.001291 on the face fixture and0.000178 on the
moving pattern. Zero removes the formation expansion term; sampled full-chain mean source-mapping
drift was about-0.000003nits on the face fixture and-0.0098 to-0.0112nits on the pattern. These are
measurements, not approved tolerances, proof of every-pixel zero or a perceptually uniform slider.

The30point endpoint/JD4 grid completed across those sources. At fixed detail, moving-pattern
endpoints851.5/1175.75/1500 produce identical measured renders: the budget binds. Reporting them as
three distinct intent outputs would be false. The face fixture remains mostly endpoint-responsive.
The detail control has measurable output authority but raises both detail correlation and flat
residual energy. At endpoint1500, JD4target1→1.6 changed PQ-detail correlation gain1.0136→1.0501
(face) and1.0125→1.0888(pattern), while flat residual RMS changed0.4646→0.7781 and0.3648→0.4603PQ
codes. The source-fixed simple residual metric is not a certified quality objective. These two
sources do not justify a teacher tradeoff, an architecture or a claim of learned benefit.

## Hard ceiling failure

Actual native Main10 encoded/decoded output exceeded H even when float output was capped:

| Case | H nits | Maximum decoded channel nits |
|---|---:|---:|
| Face, amount0.75 |1000|1117.3289|
| Face, amount1 |1000|1110.4457|
| Face, endpoint1500/detail1.3 |1000|1170.8192|
| Face, ceiling sweep |500|555.2903|
| Face, loose ceiling |2000|1567.6762|

Decode convention is explicitly recorded: actual HEVC, swscale BT.2020 NCL limited→full GBR16,
Lanczos chroma reconstruction, /65280 then ST2084. The exact code normalization needs a neutral
roundtrip control before assigning small overshoots to compression; the large observed overshoots
cannot be called a pixel-bound pass or fixed by HDR metadata. Headroom characterization is next;
a supported encoded domain/tolerance is not frozen.

## Missing natural coverage

- Minecraft pinned4Ksource/window failed NVDEC `cuvidCreateDecoder` with CUDA out-of-memory under
  the bounded run. No lower-resolution input or software decode was silently substituted.
- HungerGames pinnedsource declares BT.709 primaries/matrix and limited range but lacks a transfer
  tag in current ffprobe output. Strict native RC input validation rejected it. Historical inventory
  assumptions are not a silently accepted runtime declaration.
- Natural-source amount/interaction/temporal calibration is therefore missing. These sources cannot
  be counted as passed cases, and no trained model can be qualified using only these small fixtures.

## Measurement hygiene

The first colour helper used a mask requiring reliable output chroma for both hue and chroma ratio.
That allows neutralized output samples to disappear from the ratio. Measurements with no
`measurement_schema` retain that historical definition and are not accepted as source-fixed chroma
response gates. New `rc-measure/2-source-chroma-support` rows use source-only chroma support; hue
reports its separately valid sample count and neutralized fraction. No stored result was relabelled.

One900second serial matrix job reached its deadline after completing face joint/interaction/ceiling
and pattern joint matrices plus eight pattern interaction rows. Completed records are retained;
resume skips those exact settings and continues the remainder. Deadline is not a scientific pass.
No teacher selection, labels, training or application work has occurred.

## Follow-on controls

The uncompressed neutral P010 control confirmed the measured decode normalization: white code940
reconstructed GBR16=65283. Dividing by65280 gives4.60e-5 normalized error versus0.00385 with65535.
Thus the large decoded excursions above are not explained by the suspected scaling convention.
`decode-normalization-control.json` records all seven code-level controls and the exact command.

The completed pattern ceiling sweep also failed at H500: maximum decoded channel580.1255nits.
At H1000/2000 it stayed591.0636nits, demonstrating a legitimate loose-cap no-op rather than a
requirement to reach the ceiling. Meaningful static protection tests passed: shadow switch is
exactly inert at LOOK1.25; at1.5 it changes2304fixture pixels and lowers added chroma. The pale-colour
fixture exercises the sky switch at both requests. Interior Y drift stays at numerical-noise scale;
this does not promise full-chain independent saturation.

On the controlled18frame occupancy/flash/cut sequence, per-frame reference amplitude produced a
maximum nonflash background step0.106960nits. Shot-min removed that step but averaged515.046nits
of amplitude shortfall against the reference. The2%-rise candidate retained the0.106960 entry step
and averaged184.564nits of amplitude shortfall. All three held renderer white exactly on the
explicit flash. These data expose a stability/target-fidelity tradeoff; none is selected as an RC
law. The temporal experiment's Windows memmap cleanup error was repaired without rerendering the
already completed reference case; numeric results are retained under `phase2/temporal/results.json`.

Face-only internal-ceiling characterization at requested H1000 found decoded maxima1072.1301,
1010.6980 and950.4904nits for internal ceilings950/900/850 respectively. This is not a qualified
15% headroom rule: changing the formation ceiling also changes JD4/PTW, the population is one
fixture, and the required H500 case plus actual encoder/decoder profiles need separate checks.

Host headroom recovered to over5GiB. A CUDA-required decoder-only diagnostic at2GiB process-tree
commit succeeded on the unchanged Minecraft10bit source; the original768MiB low-memory diagnostic
could not create NVDEC. The native natural-window rerun uses that separately recorded2GiB operating
envelope, still below the workstation4GB safety maximum, serial and10%CPU capped. This does not
change a qualification memory budget or erase the original failure. No CPU fallback is counted.

## Natural-window result after decoder isolation

The unchangedMinecraft53frame state-origin window completed under2GiB. At amount0/.25/.5/.75/1,
the maximum decoded channels were426.568/954.507/1446.083/1653.612/2039.691nits; corresponding
maximum decoded Y at1 was1470.249nits. Float maximum at.75/1 was1000nits. Intermediate expansion
field error remained below0.001098 of reference expansion; zero mean source-mapping drift across
the sampled frames was at most4.6302e-5nits. This is a natural-source counterexample to a small
fixed encoded margin, not permission to weaken H. These reports include the manifest's full state
origin/preroll/lookahead window (78.954–81.125s), not just the0.5s requested core; no teacher label
or final qualification score is derived from that expanded window.

Minecraft is no longer missing from calibration. HungerGames remains excluded for absent transfer
metadata. No explicit interpretation override was introduced. A second declared natural source
would require a recorded manifest amendment; original hashes and failures remain untouched.

## Margin transfer and resource preflight

The full natural internal-ceiling sweep rejected every candidate at requested H1000: internal
ceilings950/900/850/800/700/500 decoded to maximum channels1967.562/1936.547/1687.162/1595.662/
1433.550/1173.123nits. The final500nit case was resumed from retained evidence after a job deadline,
not dropped. Its decoded Y maximum was854.083nits, illustrating why checking Y alone is insufficient.
The internal-margin candidate is rejected as a complete fix for the declared channel and Y cap.

A separate output-only spatial ray-guard experiment uses the exact native P010 pack and actual
single-frame NVENC/decoder path on one captured frame. Its initial decoded maximum was1581.607nits
in358pixels, Y1244.699nits. The first long job hit its deadline mid-experiment; iteration evidence is
retained and the bounded continuation will decide only single-frame feasibility. It is not a
runtime retry policy, full-clip safety proof or a production modification.

The unthrottled matched resource characterization refused to start: GTX1650SUPER driver610.88 was
already20% utilized with2045MiB occupied. No throughput/memory acceptance numbers were produced.
The protocol remains recorded in `rc_resource_check.py`; quota-limited render timings are not
substituted as performance qualification. A quiet-session resource run remains unmet.

## Output-only guard feasibility outcome

The captured natural frame reached the declared decoded channel/Y bound after eight bounded
spatial ray corrections using actual native P010 packing and a single-frame NVENC roundtrip.
Maximum channel1581.607→983.516nits; final Ymax924.019nits. Affected area2.896%, minimum local ray
scale0.5325, mean luminance loss0.62321nits, p99 loss11.47489nits. Source-fixed PQ-detail correlation
gain after the guard was0.99730 relative to the unguarded HDR capture. Float chroma-radius ratio
was1.0; this does not certify decoded colour or perceptual preservation.

This is a positive feasibility result on one frame, not a selected runtime guard. Eight actual
encode/decode corrections are not silently inserted into rendering, their time is not a useful
inference-cost claim, and a per-frame adaptive map could flicker. The native bounded implementation,
actual full-clip safety/temporal behaviour, H500/2000 limits and resource gates remain unmet.
No teacher/data/model milestone follows from this isolated result.

## Native reconstruction candidate

The isolated GPU probe reuses the native resampling convention, explicit PQ/BT.2020 decoding and
eight radius12 spatial-minimum ray corrections. At horizontal chroma position0, it matched the
same explicitly positioned uncompressed decoder with mean0.01217/max0.11165 ten-bit PQ-code error,
inside the predeclared0.1/1 gate. Position128 gave mean0.01190 but max1.25114codes (eight samples
above1), failing that approximation gate at border pixels. The failing threshold was not widened.

At a model target800nits, modeled final maxima were800.676/800.272nits. Actual single-frame
encoded outputs measured with the original automatic-siting decoder still reached1140.154/
1231.522nits respectively. The position0 approximation comparison and automatic decoded check
are not identical siting contracts; matched-position decoded measurements must be retained separately
before attributing their difference solely to the codec. Neither result is a delivery-cap pass.
Diagnostic timings include setup/download and are not a throughput benchmark.

Remux-only center signalling on the original face/Minecraft files was recognized by ffprobe but
left the current measurement decoder's pixels/maxima unchanged. Metadata alone does not repair
the pixel bound. The uncompressed original pack/reconstruction already reached1364.238nits in
338pixels on the captured frame, independently of compression. Both the reconstruction model and
the actual lossy delivery path therefore belong in guard qualification.

## Renderer preservation and gate review

The experimental reconstruction/guard probe is not invoked by `state_aware_gpu`. After linking the
new variant, the retained face-sequence plan rendered byte-identical PQ samples: SHA-256
`e6b604cb0ba90d47bc944de4ec9c2b24ba287dc9ed8c04ab86eb98504b9029d6` on both versions. The exact
calibration executable was retained as `phase2/state_aware_gpu-66d0a38ebc01.exe`; its frozen manifest
was not rewritten to pretend later builds are the measured binary. Matching runtime libraries and
the unchanged detector package remain in the existing build staging directory.

Reviewed the active GOAL and the supplied historical state-aware goal after the bounded calibration
round. Joint analytic-stage interaction and quality-versus-cost remain the purpose; this round
establishes native controls and response measurements, not learned quality. Gate2 does not pass:
no actual encoded-cap guard is qualified over clips/the proposed H domain, no temporal target law
is selected, natural coverage is limited and a quiet resource run remains unavailable. Numerical
quality tolerances and the startup default are not frozen by these experiments. No phase3 targets,
teacher selection, fitting, RC label or production/default/integration decision follows.

The production caller signals left chroma location. The corrected target600 run used model hpos128,
encoded `chroma_sample_loc_type=0` (left), and decoded at left: maximum channel1038.189nits,
maximum Y840.928nits over all53 frames. Target650 failed at1088.060nits; target550 failed at
1065.674nits. Target500 held877.893nits max channel and726.325nits max Y, but affected10.683–
13.948% of pixels and lost6.55231nits mean luminance. The center-signalled/center-decoded983.240
result is diagnostic only and must not be used for the production gate. No fixed target tested
here is an accepted H1000 guard; the supported H domain, encoded guard, temporal stability and
resource budget remain unresolved.

Lossless Main10 isolation failed byte identity (maximum decoded P010 code error12), and codec
plane attribution shows Y/Cb/Cr changes, not a bit-exact cap-preserving reference. The current
NVENC path is not a proven pixel-bound enforcement mechanism.

The final resource preflight refused the matched workload: GPU utilization45%, 2206MiB/4096MiB
device memory occupied and4.74GiB available host physical memory. No latency or memory acceptance
result exists. This is a blocker, not a zero-cost claim.

The combined chroma-attenuated 700/0.25 run reached the decoded cap on the same window at 953.166
nits max channel, with 2.254 nits mean luminance loss and a 0.27063-nit max mean-loss step. This
is a candidate encoding constraint only; its chroma loss, temporal stability, full-domain coverage
and resource cost are unresolved. It does not reopen teacher generation or authorize an H1000 label.

The target500 production-left run did hold the decoded cap at877.893nits max channel and726.325nits
max Y over all53 frames, but only after affecting10.683–13.948% of pixels, losing6.55231nits mean
luminance and reaching a0.41966nits per-frame mean-loss step. This is a feasible but materially
lossy constraint point, not an accepted H1000 guard. The target550/600/650 runs failed the channel
cap. No fixed target tested here is selected for RC delivery.

## Local authority and gradual temporal controls

The matched-resolution face envelope completed with u0.25/0.5, amplitude multipliers
0.996/0.998/1/1.002/1.004 and J1.56/1.58/1.6. All decoded caps held. Full-reference and both
intermediate-amount replays were exact on the sampled fields. At u0.25, analytic/best fixed-J
field MAE was0.00164303nits versus0.00140283 for the joint grid; at u0.5,0.00164865 versus0.00130751.
The J response orthogonal to the local N response had RMS0.09108–0.09138nits per g-unit at u0.25
and0.11774–0.11832 at u0.5. J finite-step refinement differences were0.00031 and0.00346 per g-unit,
respectively. This resolves nonredundant local numerical response on these samples, not desirable
detail/noise balance, meaningful perceptual improvement, global optimality or learned usefulness.
Evidence: `phase2/authority-local-face/`. The completed pattern extension is recorded below; natural local coverage remains pending.

The18-second12fps gradual occupancy/fade/joint-trajectory probe completed. Additional recovery
times0/0.1/0.5/2s all held the decoded cap. Duration-weighted field MAE versus the unsmoothed joint
baseline was0/0.136756/0.406599/0.534978nits; positive recovery times each added a0.408427nit maximum
nonevent background residual step. Tail background residuals after16s were zero. Continuous versus
preroll rendering matched native state and all138 emitted decoded frames exactly. The unsmoothed
forced trajectory's error versus the fixed expansion reference was0.00218288nits; this is not a
calibrated control policy. Evidence: `phase2/temporal-joint-12/`. The completed cadence extensions are
recorded below; preservation/temporal acceptance remains open and no maximum becomes a perceptual tolerance.

## Fair analytic reuse and source-moment screen

Current source/timeline analysis is already a full reference-default D>J>V render. Its reference
statistics can be reused by an analytic comparator; the separately planned reference is unambiguous
evidence. Do not manufacture learned savings by charging duplicate reference renders or encodes.
Removing counterfactual J from a future source-only analysis path is a possible saving, not a
measured one. Common source/D/delivery and actual feature/inference costs must remain included.

On the3672-frame calibration title, source m1/m5 matched exactly between unplanned analysis and
planned reference. Amplitude matched on3533frames; maximum absolute difference0.000366211nits,
mean0.000003998. Formation m1/m5 maxima differed by4.47e-8/7.45e-9. These post-PTW diagnostics
are not proof of bit-identical post-J fields or delivered colour. Keep planned reference evidence
authoritative rather than silently swapping the two paths. The source-only formula
`A_source=min(1297,0.6*203*m1_source/m5_source)` produced duration-weighted absolute amplitude-only
proxy0.0128745nits, median0, p950.115278, p990.183482 and maximum0.185525nits on the fixed logged
formation field. This is not actual coupled native error or a tolerance. It warrants a cheap native
analytic baseline before any learned-cost claim. Evidence: `native-reference-full-title-r2/`
`reference-statistics-reuse.json` and `source-moment-screen.json`. No teacher or model was selected.

## Completed whole-title and cadence extensions

The3672-frame1920x1036 Minecraft calibration title passes H1000: maximum decoded channel987.393941
nits and Y963.700667nits, exact native/decoded P010 SHA256 and declared Main10/BT.2020/PQ/limited/left
tags. Three1224-frame checkpoints cover the title without gaps or overlapping selection. The original
schema3 native-producer provenance remains disclosed; the new bounds checker pins its code/helpers,
inputs and decoder. This title remains excluded from unseen model qualification. Evidence:
`native-reference-full-title-r2/h-1000/bounds-chunks/results.json`.

The local pattern envelope passes all decoded caps and exact sampled repeat fields. At u0.25,
analytic/best fixed-J MAE0.00901519nits becomes0.00741429 for the joint grid; at u0.5,0.00313429 becomes
0.00210915. J's component orthogonal to local N has RMS0.26831–0.32837 per g-unit across the sampled
cases. J finite-step refinement differences0.02140–0.03886 are not negligible: this demonstrates a
nonredundant finite response, not a converged infinitesimal derivative or perceptual value.
Evidence: `phase2/authority-local-pattern/`. No head or teacher is selected.

All18-second gradual-source/joint-trajectory cadence variants pass decoded caps and exact native
state/decoded-output preroll reconstruction. Duration-weighted field error versus the matched
unsmoothed trajectory is:

| Cadence | Recovery0.1s | Recovery0.5s | Recovery2s | Exact preroll frames |
|---|---:|---:|---:|---:|
|12fps|0.136756|0.406599|0.534978|138|
|24fps|0.176828|0.426418|0.540617|276|
|Alternating24fps-average|0.158976|0.405753|0.524189|276|

Errors are nits. Every positive recovery time added the0.408427nit maximum nonevent background
residual step; all tail background residuals after16s were zero. The unsmoothed forced trajectory's
fixed-reference target error was0.002183–0.002193nits. These results favor no additional amplitude
filter without establishing acceptable learned-controller jitter, natural-motion preservation or
exact cross-cadence invariance. Evidence: `temporal-joint-12/`, `temporal-joint-24/`, `temporal-joint-variable/`.

For matched calibration comparisons, use the instantaneous feasible amplitude at each source PTS
as the baseline (additional recovery time 0 s). Weight field-error samples by elapsed source time,
not frame count; keep the existing cut/reset and shot-white rules. Require identical state and
decoded output for replay of identical inputs on the same backend. Replay equality is a correctness
check, not a bound on differences between two policies. Do not adopt 0.408427 nits as an allowed
natural-motion step: it was the additional step produced by a filter on a controlled background.
No learned-controller jitter tolerance follows from these runs.

## Whole-title guard attenuation diagnostics

The completed H1000 title's native pre-pack guard lost0.122674nits duration-weighted mean luminance,
0.398728% of total pre-guard luminance. Frame-mean loss p50/p95/p99/max was0.027064/0.474014/
1.393161/2.835066nits. The maximum relative frame-mean loss was13.5714%, at frame2567/PTS107065,
whose pre-guard mean was20.8900nits. Uncompensated mean-loss steps reached1.404663nits. This is a
real preservation risk despite the hard-cap pass: aggregate means cannot certify worst-highlight
structure, local contrast or visibility, and motion/cuts confound the uncompensated temporal step.
No allowed-loss threshold is selected from these maxima. Evidence:
`native-reference-full-title-r2/guard-aggregate-diagnostics.json`, bound to the retained observations.

## Natural local authority and intermediate ceilings

Minecraft local authority at u0.25/0.5 completed with exact sampled repeat fields and all decoded
caps held. Analytic/best fixed-J MAE0.02280347/0.01241756nits became0.01886708/0.00942349 for the
joint grid. J's orthogonal component RMS0.34553–0.46926 per g-unit exceeded the finite-step refinement
differences0.04065–0.05285, establishing nonredundant finite local response, not a converged derivative,
perceptual advantage or learned usefulness. Evidence: `authority-local-minecraft-u.25/` and `u.5/`.

Intermediate H checks use the same pinned settings, native lossless profile and explicit-left decode:

| Window | H nits | Maximum decoded channel | Maximum decoded Y | Mean native guard loss |
|---|---:|---:|---:|---:|
|Face16frames|750|725.079778|710.723448|0.103283|
|Face16frames|1250|1205.179526|1187.933651|0.119073|
|Face16frames|1500|1451.575392|1434.236528|0.074070|
|Face16frames|1750|1526.832677|1511.049788|0|
|Minecraft53frames|750|730.724283|725.672007|0.953038|
|Minecraft53frames|1250|1213.499578|1200.304104|0.041562|
|Minecraft53frames|1500|1456.679317|1418.929984|0.014467|
|Minecraft53frames|1750|1703.116455|1529.762889|0.000669|

All values are nits. All coded native samples matched exactly and HDR tags passed under schema4
checker/helper identity binding. Face H1750 is a legitimate loose-cap case, not a failure to reach H.
Together with prior H500/1000/2000 windows and whole-title H1000, this expands measured delivery
coverage; it does not prove all source/H combinations or accept preservation loss. Evidence:
`reference-intermediate-face_fixture/` and `reference-intermediate-minecraft/`. The prepared native
source-moment comparison is the remaining bounded discriminator, not permission for another grid.

## Goal review before the next decision

Reviewed the active GOAL and archived `state-aware-execution/goal.md` and `model-goals.md`. Their
still-relevant principle is joint analytic-stage reasoning that earns its quality/cost, with
source-fixed metrics, matched analytic baselines and explicit failure outcomes. The archived
architecture, v3 formation, spatial maps, stage-order search, storage policy and preference work
remain superseded. Current v4 N/J response is demonstrably coupled, but distinguishability is not
the promised useful learning. Do not turn reference reproduction into ideal-HDR supervision or
create a detail/noise tradeoff from the small measured field-error improvements. The native analytic
comparison must inform an explicit preservation/usefulness contract; Gate2 is not closed here.

## Native source-only/reference-moment discriminator

The corrected `rc_analytic_compare.py` completed all12candidate renders at u0.25/0.5 across face,
pattern and Minecraft. Every actual decoded cap passed. The first attempt stopped because a decimal
prefix was interpreted by `Path.with_suffix` as an extension; retained failure artifacts were not
relabelled. New prefixes use u025/u050 and the successful runs are `analytic-compare-r2-*`.

| Source | u | Reference-moment field MAE | Source-moment field MAE | Delivered Y MAE between policies | Maximum delivered RGB difference |
|---|---:|---:|---:|---:|---:|
|Face|0.25|0.00164303|0.00164303|0|0|
|Face|0.50|0.00164865|0.00164865|0|0|
|Pattern|0.25|0.00901519|0.02312225|0.00948041|7.554134|
|Pattern|0.50|0.00313429|0.03178939|0.05163892|9.051497|
|Minecraft|0.25|0.02280347|0.02280347|0|0|
|Minecraft|0.50|0.01241756|0.01241756|0|0|

All values are nits. Field MAE is sampled every sixth frame; delivered differences cover every frame
and are duration-weighted. Equality on face/Minecraft has an important scope limit: their reference
amplitude is endpoint-limited at1297 throughout all16/53frames. The pattern is budget-limited,
reference amplitude340.807–345.924. The full-title source-only screen already exposes differences
outside that natural window, but is not a native paired-output measurement. No baseline is declared
universally equivalent or perceptually adequate from these numbers. Encoded file hashes differ even
where decoded pixels match; container byte identity is not claimed.

All six face/pattern/Minecraft local envelopes attain their minimum sampled mean field error at the
same tested point: amplitude multiplier1, J1.56, the inward J boundary. Their sampled maximum field
errors also decrease, from1.073–2.243 to0.913–1.972nits. This demonstrates a finite correction but not
scene-dependent optimal controls, an interior optimum, a teacher, or a reason to fit a model instead
of using a deterministic adjustment. Do not expand the grid solely to manufacture such a reason.

The bounded discriminator is complete. Gate2 remains open at a design boundary: allowable absolute
preservation loss, learned-controller temporal deviation and a worthwhile quality/cost gain remain
unjustified. The current hard-cap profile is measured, not quality-approved. Reference fidelity,
preservation and useful learning must not be collapsed into one pass. No target generation, fitting,
production-default change, CQ16/player qualification or application work follows from this result.

## Approved preservation measurement panel — implementation evidence

The user approved the quality-first contract structure and one bounded panel, without teacher labels,
training or numerical quality thresholds. `rc-preservation/2` now separates signed/absolute field
errors, base drift, darkened/bright-neutralized source support, per-pixel chroma ratios, structural
gain/residual/orthogonal errors, fixed-patch contrast and known-integer-motion temporal residuals.
Ten deterministic counterexamples and five invalid-input cases pass. Exactly flat contrast stays
zero/ratio undefined; a source-relative isoluminant colour-loss control exposes damage before the
guard even when every delivery-attribution difference is zero. Source-relative changes remain
diagnostic because approved tone/chroma/PTW may intentionally change them. Natural motion and
subpixel-flow qualification are not claimed.

The selective capture option passed exact-stage, state-record and P010 parity on the16-frame smoke.
Pattern u0.5 reference/source/fixed-J1.56 samples were acquired; both analytic observation streams
match retained results exactly. Worst-frame acquisition replayed all2569original state updates and
captured only frames2566–2568; their native P010 samples exactly match the whole-title reference.
Bounded startup timeouts and their unresolved cause are retained in the protocol; successful
recovery was not relabelled as the first attempt. Stage preservation measurements follow separately.
Evidence: `phase2/preservation-panel/`, including `metric-validation-v2-diagnostic.json`, capture
receipts, the fixed panel manifest and immutable historical records.

Pattern stage-panel reference/source policies completed all three declared samples. The fixed-J
policy completed frames0/6 before its frame12 guard launch stalled and the bounded job expired.
Frame12 completed separately in `measure-pattern-fixed-tail/`; completed samples were not rerendered.
Consolidation retains both checker receipts, enforces identical measurement/input/decoder identities
and reconstructs sampled delivery and matched-policy temporal intervals across the split from the
retained outputs. A fragment's initial-frame temporal value is undefined, not a zero-error pass.
All pattern stage outputs retain exact isolated/native coded-sample comparisons. The two natural
triplets remain the final declared measurements; no new control grid or source population is added.

### Numerical limits proposed for review (not training criteria)

Keep **zero permitted decoded overshoot** under the named reference decoder and **zero differing
coded samples** for the lossless identity check. For replay of the same source, settings, binary and
state on the same backend, require identical emitted samples. These numbers test contracts that
specify exactness. They are not acceptable-damage estimates. The 0.001-nit native float runtime
allowance and 1e-6 PQ-code synthetic measurement check belong only to their respective stages.

For a matched-policy *regression* claim, propose a nominal **zero additional loss** margin on each
reviewed lower-is-better metric, with its own source-fixed support. If the paired difference could
have either sign within established measurement uncertainty, report it as unresolved, not a gain.
On a known static hold with identical source, settings and settled state, propose zero **additional**
controller-induced decoded step; do not extend that rule to cuts, intended changes or moving shots.
These are comparator-relative engineering proposals, not evidence that either output is acceptable.

Absolute limits for highlight contrast loss, hue/colour loss, expansion error, natural-motion jitter
and the minimum worthwhile quality gain remain undetermined. Neither a measured maximum nor a
single 10-bit code defines a perceptual limit. A policy that wins only on expansion-field MAE does
not pass the quality-first contract. Review the absolute damage and the matched quality tradeoff
before selecting a teacher; do not weaken the ceiling or retune on held-out titles.

### Completed matched stage panel

All 18 declared case-sample measurements (six cases, three samples each) passed coded-sample identity
and the H1000 guarded decoded channel/Y cap. Overlapping policy samples are not independent frames.
The typical case resumed at capture index 8 (native frame 48); the worst case resumed at index 2
(native frame 2568). After the final encoder startup timed out, a bounded direct SDK encode reused
the saved packed frame. Both plain and guarded P010 digests were verified against their lossless decodes;
the guarded frame also matched the retained native delivery. The report restores cross-fragment
temporal intervals. It reports no quality pass. Evidence: `phase2/preservation-panel/panel-report.json`,
SHA-256 `dc21414aaddcfbcee7d393e0ecfeb85626bb037d8e79d7495d6b7159711200d9`.

| Case | Pre-guard expansion MAE | Total delivered Y MAE | Largest absolute pixel Y change | Highest decoded channel |
|---|---:|---:|---:|---:|
| Face, 25% | 0.001643 | 0.0828 | 12.625 | 535.430 |
| Pattern, 50%, reference moments | 0.003134 | 2.1875 | 15.539 | 437.839 |
| Pattern, 50%, source moments | 0.031789 | 2.1258 | 15.601 | 437.839 |
| Pattern, 50%, fixed J1.56 | 0.002109 | 2.1876 | 15.523 | 437.839 |
| Minecraft typical window, reference | 0 (self-reference) | 1.2076 | 256.015 | 974.846 |
| Minecraft worst-loss triplet, reference | 0 (self-reference) | 2.5034 | 732.078 | 973.066 |

All values are nits. MAEs average the three frame statistics equally; maxima are not whole-title claims.
Total delivered change is guarded decoded output minus pre-guard formed RGB, not error against ideal HDR.
On the worst triplet the mean absolute Y change from unguarded 4:2:0 delivery was 0.3693 nits; the
mean absolute difference between guarded and unguarded decoded streams was 2.6425 nits. These MAEs
are not additive. At PTS 107107 contrast fell from 93.567 to 74.010 PQ codes in tile (320,512):
a 19.557-code loss over the whole tile, of which 51/4096 pixels met source-highlight eligibility.
This is localized structure loss despite exact coding and cap compliance, not a calibrated visibility threshold.

Fixed J1.56 improved pattern expansion fidelity but did not improve total delivered Y MAE over the
reference-moment policy. Source moments had the lowest total Y MAE but the largest expansion error.
Neither comparison demonstrates a scene-aware quality gain. Retain the exact technical limits and
the proposed non-regression rule above; do not accept the observed loss as a new allowance. Gate 2
remains open for preservation/usefulness review. No further sweep, teacher or training is implied.

### Candidate A: localized contributor trial

Three retained worst-loss frames, unchanged H1000 lossless/explicit-left profile. Instead of
applying the minimum ray factor across a 25×25 neighbourhood, each violating reconstructed channel
selects the input pixel with the strongest positive estimated response to RGB-ray scaling. The
estimate composes signed left-pack and Lanczos weights and uses a continuous PQ derivative;
actual quantized reconstruction is checked after each update, not certified by that derivative.
Same 970-nit internal target and eight updates. This is an isolated diagnostic, not a native renderer change.

All three coded-sample comparisons were exact. Candidate decoded maxima: RGB 982.549 nits,
Y 963.634 nits. Equal-frame total delivered Y MAE fell from 2.5034 to 0.6007 nits; worst pixel
absolute Y error fell from 732.078 to 713.436 nits. At PTS 107107 the target tile (320,512)
retained 91.773 of the formed 93.567 PQ-code contrast, against 74.010 with the existing guard.
Worst signed tile contrast loss across the triplet fell from 19.557 to 3.053 codes. Both
uncompensated interval peak residual steps decreased; this is not natural-motion qualification.

Do not promote: absolute contrast error increased in 12, 23 and 25 tiles respectively.
Largest additional absolute contrast error: 0.987 PQ code at (320,640), PTS 107107
(formed 42.890; existing 42.903; A 41.889). Mean hue error also increased slightly on two
frames. No acceptance tolerance covers those trades. Stop at the prespecified triplet; the
hard cap passed here, not on the full title or other H settings for A. Evidence: `phase2/candidate-a/`
(`staged-0..2`, `paired.json`, `run-staged.sh`); startup timeouts and interrupted checkpoints
are not quality or cost results. Gate 2 and the reference renderer remain unchanged.

### Independent contrast calibration

The [registered synthetic matrix](rc-v1-calibration-protocol.md#independent-known-signal-calibration-registered-before-execution)
used no candidate output or natural footage. All three seven-frame 24 Hz streams matched their
native P010 digests exactly; Main10/BT.2020-NCL/PQ/limited/left signalling passed. Identical
repeated frames decoded identically; all three full-frame inactive controls matched between streams.
Peak decoded channel/Y across the streams: 854.135/764.758 nits. This was nonbinding H1000 content,
not a new ceiling-domain test. One pack subprocess timed out; existing packed frames were retained.

Paired worst additional absolute tile contrast error, evaluated against the formed reference:

| Injected error (PQ codes) | Decoded min | Median | Max |
|---:|---:|---:|---:|
| 0 | 0 | 0 | 0.00025 |
| 0.125 | 0 | 0.160 | 0.318 |
| 0.5 | 0 | 0.571 | 0.610 |
| 2 | 1.167 | 1.749 | 2.337 |
| 8 | 7.252 | 7.593 | 8.180 |

Each row covers 36 conditions at three distinct active phases; the exact duplicate is not weighted
twice. These are deterministic stimulus ranges, not independent-title confidence intervals.
Zero-dose tiles share an active atlas with perturbed neighbours; their small nonzero maximum
is not full-frame repeat noise. At doses 2 and 8 the measured reduction in paired worst shortfall
was positive in every measured condition (minima 1.716 and 7.590 PQ codes). At 0.125 and 0.5
it could be zero or slightly negative even with a positive programmed benefit. Hypothetical float
doses do not specify what reaches the screen. Compare the delivered signals, with a separately
decoded clean control; neither a codec code nor the large-dose positive control is a quality limit.

Decision: **no positive local-loss allowance or minimum worthwhile gain can be inferred from
these stimuli**. Keep zero additional loss for engineering non-regression; do not promote A.
A visibility claim needs observations under documented HDR viewing conditions; a worthwhile-gain
claim additionally needs an acceptance criterion and independent eligible titles. No human data,
candidate retuning, held-out evaluation or training here. Full rows, hashes, repeat identities,
stimuli and tags: `phase2/independent-contrast/`; results SHA-256
`f1d171050dc226d90489fe78823b1dfc9292fecc493623d42f75c5413922d1f2`.

### Chroma-locked luma restoration result

All three matched outputs reproduced the chosen per-pixel RGB reconstruction exactly, with
bit-exact coded samples, declared Main10/PQ/BT.2020-NCL/limited/left tags and decoded maxima
973.066 nits channel / 963.396 nits Y. No registered tile had greater absolute contrast error.
At PTS 107107 the (320,512) tile retained 88.680 of 93.567 PQ codes of contrast, versus 74.010
with the reference. Equal-frame mean absolute Y error fell from 2.503 to 1.590 nits; worst pixel
error stayed 732.078 nits. Both sampled temporal residual RMS steps fell; this is not motion qualification.

**Do not promote.** Tile standard deviation improved while all three frames had higher high-pass
structure-error RMS and higher mean hue error. The maximum frame structure RMS rose from 1.414
to 2.160 PQ codes. Fewer source-supported colours were lost, but keeping the same packed UV does
not keep decoded linear hue fixed when Y′ changes. The measured result rejects tile contrast alone
as a preservation test. No new allowance or visual threshold. Retain `phase2/luma-restore/frame-{0,1,2}`
selection/encoding receipts, matched metrics and outputs. This offline guard did not replace the
renderer; no further fitting on the triplet or training.

### Fantastic Four independent H1000 window

The source-only screen selected 1800 s from the three registered positions. All 74 compressed
video packet hashes matched the original 4K BT.709 limited-range film, spanning original frame
PTS 1798.000–1801.042 s including keyframe lead-in. Clip-local native state started at 83 ms;
the last frame was at 3125 ms. Source and excerpt SHA-256 are in `phase2/ff-first-steps-window/manifest.json`.
This film and overlapping trailer footage are calibration only, not held-out qualification.

At 1920×1080, all 74 frames passed native P010 sample identity and explicit-left decoded bounds:
highest RGB channel 970.881 nits, highest Y 953.675 nits, mean native guard luminance loss
0.05147 nits. Main10/BT.2020-NCL/PQ/limited/left stream tags passed. Evidence:
`phase2/ff-first-steps-window/delivery/results.json`. This tests the existing guard on one new
film window; no unguarded comparison, perceptual acceptance, full-title or other-player claim.

### Bright-window 720-frame result

The existing H1000 reference guard passed all 720 frames. All 9,336 source frames across three
complete SDR trailers were scored before rendering. The highest-scoring 240-frame window per
title was frozen by presentation timestamp; all native observations matched those timestamps,
and every delivered timestamp matched after rebasing to zero (millisecond timebase).

| Trailer | Source frame PTS range (s) | Frames | Peak RGB channel (nits) | Peak Y (nits) |
|---|---:|---:|---:|---:|
| Hexed | 115.407–125.375 | 240 | 980.618 | 963.357 |
| F1 #2 | 104.021–113.989 | 240 | 974.024 | 963.706 |
| Project Hail Mary #3 | 44.667–54.625 | 240 | 969.517 | 963.277 |

Every lossless decoded P010 stream matched its native packed digest exactly. Main10, limited
BT.2020-NCL, PQ and left chroma tags passed on each file. No decoded overshoot. Close this H1000
guard stress test and keep the current guard; this does not qualify other decoders, ceilings or
unseen model behaviour. Manifest, brightness scores and per-title delivery receipts: `phase2/bright-720/`.

### Natural-window temporal response

Replayed instantaneous and 0.1/0.5/2 s recovery against the 720 retained feasible amplitudes,
holding JD4 and formation moments fixed. Use actual PTS intervals for updates, next-frame PTS
for duration weights, immediate downward corrections and exact resets on all 15 interior cuts.
No flash was marked. For this scalar replay the pre-ceiling mean expansion shortfall estimate is
`(feasible_amplitude - selected_amplitude) * formation_m5`; this is not a decoded pixel error.

| Duration-weighted mean shortfall (nits) | 0.1 s | 0.5 s | 2 s |
|---|---:|---:|---:|
| Hexed | 0.133 | 0.451 | 0.756 |
| F1 | 0.362 | 1.207 | 2.308 |
| Project Hail Mary | 0.129 | 0.461 | 0.870 |

The 0 s comparator has zero shortfall by definition. Longer recovery reduced within-shot scalar
variation, but lag increased on every title. At F1 PTS 109.526 s even 0.1 s recovery produced a
9.718-nit frame-mean shortfall estimate. No filtered amplitude exceeded instantaneous feasibility.
Keep no extra smoothing as the baseline; this trace does not establish visible jitter or an
acceptable deviation for a learned policy. Evidence: `phase2/temporal-natural-720.json`.

**Next TODO:** verify the strongest short-recovery event in decoded output with a matched F1
replay, preserving initialization and pre-event history. Compare temporal changes in the candidate
minus reference residual, not changes in the moving source itself; report cuts separately. Keep
numerical acceptance open pending evidence, not a tolerance inferred from this maximum.

### F1 matched decoded temporal replay

The full 240-frame H1000 window was rendered at 0.1 s recovery with the original PTS, cut/flash
flags, source moments and fixed detail. A strict comparison also exposed nonidentical formation
moments and white-state values versus the fixed-endpoint reference; do not claim exact internal
replay across different control plans. A second 0 s render used the same amplitude-to-endpoint
mapping as the lagged run. Its maximum frame-mean absolute decoded Y difference versus the
original reference was 0.000614 nits. Both new files passed native coded-sample identity, HDR tags,
timing and decoded caps. The 0.1 s run peaked at 974.024 nits channel / 963.602 nits Y.

At the preselected non-cut PTS 109.526 s the decoded lag-minus-control frame mean was −9.095 nits
(pre-ceiling trace prediction −9.718). It was −0.504 one frame earlier, then −6.181, −4.454 and
−2.558 on the next three frames. Cut transitions were excluded from residual-step metrics. This
is a measured delivery lag, not a perceptual threshold. Evidence: `phase2/temporal-f1-r01/`.

**Next TODO:** distinguish jitter from lag using a settled static hold and a known source
translation, with fixed intent and a repeatable controller perturbation. Measure motion-aligned
decoded differences against the immediate control; keep cut resets and intended transitions
separate. Do not fit a jitter allowance to this natural-window maximum.

### Controlled jitter response

Verified all 96 decoded SDR source frames byte-for-byte against a known static/translated YUV
chart. Rejected an earlier mismatched source encode and a timed-out encode, not measurement data.
Constant endpoint 0.4 versus alternating 0.37/0.43 with fixed intent and detail. Both reference
deliveries passed coded-sample identity, time alignment, declared HDR colour tags and H1000.
The matched decoded Y residual was exactly zero on all 64 non-injected frames, including both
returns to the baseline setting. Only the initial frame was marked as a cut; no flash.

Maximum frame-pair RMS step on the 15 interior intervals per injected block, linear Y nits:

| Source motion | Control at fixed pixels | Control after alignment | Injected-minus-control after alignment |
|---|---:|---:|---:|
| Static | 0 | 0 | 3.648 |
| Translation +2 px/frame | 20.233 | 0.038 | 3.660 |

Alignment excludes the wrapped edge; the unaligned measure uses the same current-frame area.
The nonzero aligned control step is not controller jitter: it occurs with fixed controls. The
paired difference isolates the injected change. The perturbation was on an internal endpoint,
not the user amount slider. Evidence: `phase2/temporal-jitter-96/result.json` and matched receipts.

**Next TODO:** review and freeze the temporal engineering criteria already supported by evidence:
no additional amplitude recovery, immediate constraint reductions, exact deterministic replay,
and zero added decoded step on a settled static hold. Use paired, motion-aligned residuals on
known translations. Neither the injected 3.660 nits nor the 0.038-nit control is a visibility
threshold for natural motion. Leave any positive natural-motion allowance unresolved.

### Source-aligned F1 temporal residual

The registered bidirectional SDR block matcher recovered the correct displacement on every
accepted synthetic block (52–55 blocks per pair, all 95 static/translation transitions).
Applied unchanged to F1, it excluded 7 cut transitions and accepted at least one block on 222
of 232 within-shot pairs. Time-weighted whole-image coverage was 8.29%; median 5.30%. On
identical accepted pixels the time/area-weighted RMS change of the lag-minus-control Y residual
was 1.276 nits aligned versus 1.414 unaligned. This characterizes only supported blocks.

At the preselected 109.526 s transition, zero blocks qualified (665 flat, 1,752 above the match
error bound, 1 ambiguous). Source bright area (Y′8≥202) changed from 15.81% to 3.95%. This
does not identify occlusions or prove a missed cut. The previously measured frame-mean lag is
valid; its motion-aligned temporal step is **undefined**, not zero. Do not loosen correspondence
filters to make the event pass or use these partial-support RMS values as an acceptance margin.
Evidence: `phase2/source-align-f1/{chart,summary,event-source,inputs}.json` and interval receipts.

**Next TODO:** before proposing natural-motion limits, test false matches and rejection on
independent source pairs with known occlusion, brightness changes and non-integer motion; quantify
precision and coverage separately, including bright regions. Do not tune on the F1 event. Keep
the immediate-response baseline; training remains gated.

Independent controls (four fresh seeded texture pairs per condition) used the same matcher.
Coverage below is of **visible eligible blocks**, not the full image denominator used for F1.

| Source condition | Visible coverage | Visible bright-band coverage | Mean position error on accepted visible blocks (matcher pixels) |
|---|---:|---:|---:|
| Integer translation | 100% | 100% | 0 |
| Translation + opaque patch | 100% | 100% | 0 |
| Translation +3 luma codes | 100% | 100% | 0 |
| Translation +12 luma codes | 0% | 0% | undefined |
| Fractional translation | 84.62% | 100% | 0.354 |
| Fractional + opaque patch +3 codes | 84.64% | 96.84% | 0.354 |

No accepted block intersected the occluder. Each accepted match on the fractional controls
selected the nearest grid displacement; it did not recover subpixel motion. Strong brightness
change alone can eliminate all support, although these controls do not identify the cause of
F1 rejection. Decision: use the estimator only as a supported-region diagnostic. Do not turn
F1's 1.276 nits into a whole-frame score or a jitter budget. Independent recipe and receipts:
`phase2/source-align-f1/independent.py` and `independent-results.json`.

### Candidate 01: provisional fitted model (not qualified)

Recipe and frozen split: [goal](../GOAL.md#start-here-in-a-new-session). Teacher: native feasible
N1500/J1.6/H1000 amplitude ÷ 1297. Output: amount × clip(source capacity × exp(clip(MLP, ±0.5)), 0, 1).
Fit: 1,008 training frames; epoch 27 of 400 selected by 12 12 12 validation MAE. A refit from the
same dataset reproduced every weight exactly (`refit.json`).

Native amplitude MAE at full expansion, nits (normalized error × 1297):

| Title (role) | Frames | Model | Source-analytic | Fixed endpoint |
|---|---:|---:|---:|---:|
| F1 (train) | 240 | 0.495 | 0.770 | 750.962 |
| Ad Astra (train) | 384 | 0.074 | 0.387 | 19.019 |
| Toy Story 5 (train) | 384 | 0.108 | 0.069 | 28.352 |
| 12 12 12 (validation) | 383 | 0.458 | 1.187 | 153.413 |
| VisionQuest (test) | 383 | 2.844 | 1.558 | 257.001 |

Held-out renders, VisionQuest at 37.5% Highlight Expansion and H1000: every policy passed coded-sample
identity, timing, HDR tags and decoded H1000 bounds (model peaks: 969.517-nit channel, 706.117-nit Y).
Decoded linear Y against the matched teacher render (teacher mean Y 24.671 nits):

| Policy | Mean Y MAE | Worst-frame MAE | Largest pixel error |
|---|---:|---:|---:|
| Model | 0.00650 | 0.0352 | 14.223 |
| Source-analytic | 0.00589 | 0.0291 | 13.526 |
| Fixed endpoint | 3.104 | 26.046 | 306.996 |

Decision: usable and bounded, but no held-out advantage. The validation gain over the analytic
policy did not transfer to the test title, and the model is also worse on Toy Story 5. Gate 4
fails: the analytic policy wins, so the model is rejected for full standalone qualification.
VisionQuest has now been used once for this recipe; do not tune on it.

The teacher explains the result. The source-analytic law tracks it to a mean of 0.07–1.56 nits
of amplitude per title, out of a 1,297-nit range. On the test window a perfect learner could
remove at most the analytic policy's 0.0059-nit decoded mean-Y difference. Together with the
earlier local N/J envelopes, which all bottom out at the same point, this leaves nothing
content-dependent to learn under this teacher. More titles would not change that.

Export: `controller.onnx` uses only the compiler op set (Conv, Relu, Add), with frames on the last
axis: input [1,50,1,256], zero-padded. Standardization and the ±8 input clip are 1×1 convolutions
and ReLU. The scalar tail (log-gain clip, exp, capacity, amount) stays outside the graph. ONNX
Runtime and the compiled Halide CPU and CUDA controllers match the trained reference across all
1,774 frames plus 64 boundary fixtures, including ±20σ inputs that drive the clip: at most 3.7e-8
log gain and 1.8e-7 normalized endpoint. A per-frame [1,50,1,1] graph had failed CUDA generation
(Anderson2021: zero parallel tilings); the frame axis supplies the parallelism. For the held-out
window at 37.5%, both native controllers write a plan byte-identical to the verified model render,
so its rendered error is zero by replay identity (`package/parity/rendered-identity.json`).
Configure with `-DHALIDE_ONNX_RC_CONTROLLER=<controller.onnx>` to build `rc_controller_probe`.

Invocation (H1000 lossless; writes `<work>/model/output.mkv` and its delivery receipt). Without
`--model` it renders the source-analytic policy to `<work>/analytic/`. `--avoid contact|guard` first
lowers each frame to the largest endpoint without channel ceiling contact or delivery guard action,
using up to 13 checkpointed probe renders. Rerun the same command to resume after a job-limit stop.

```
python -B tools/state_aware/rc_candidate.py --model G:/scene-director-artifacts/cmake-build-director/rc-v1/candidate-01/package --input "<limited BT.709 SDR file>" --work <new G: directory> --amount 0.375 --start 32 --seconds 4
```

A 0.5 s VisionQuest smoke run passed every delivery check (12 frames; 800.919-nit channel and
703.559-nit Y peaks). Under the default 10% CPU cap, decode-heavy verification exceeded 900 s. Two
Python-launched 12 12 12 renders produced no output within the limit, but the same commands
completed when run directly. The cause is not established. The held-out renders used direct
`--dump-p010` files with the same check (`rc_candidate.verify`). Run long windows under
`--benchmark`, which keeps the memory and time limits. Decoded PQ now uses an exact
65,536-entry lookup table, verified against the per-pixel decode.
Evidence: `rc-v1/candidate-01/{dataset,scores,rendered-comparison,decoded-comparison,refit}.json`,
`example-*/delivery.json`, `package/{model,export}.json`, `package/parity/parity.json`, `cli-smoke/`.

**Next TODO:** review the non-preference teacher (phase 3) before any Candidate 02. A useful learned
controller needs a target with content-dependent optima. One example is the largest amplitude
that meets the preservation limits, and those limits are still unapproved (Gate 2). Full-clip
qualification is reserved for a candidate that passes Gate 4.

### Option B teacher pilot (calibration only)

On 2026-11-25 the user selected option B and this bounded pilot. Registered before rendering
(`rc-v1/teacher-pilot/protocol.json`, SHA-256 `2b12fff902034dc0bec294f766fe36354769fb7ff3ca298e26ee6266f4693082`):
the three bright 240-frame calibration windows (Hexed, F1 trailer 2, Project Hail Mary trailer 3) at
normalized endpoint levels 0, 0.25, 0.5, 0.75 and 1 (N203–N1500), J1.6, H1000 and lossless reference
delivery, capturing every 24th frame. Loss is the worst signed 64×64-tile PQ-code contrast loss from
the formed (pre-guard) frame to the decoded delivery, over tiles containing source highlights. The
choice is the largest level whose loss is within the limit. All 15 renders stayed under the decoded
H1000 cap. At level 1, Hexed decodes to the same frame hash as the retained reference, so capture
does not perturb rendering.

| Window | Level | Mean amplitude (nits) | Guarded frames | Ceiling-contact frames | Worst sampled loss (codes) |
|---|---:|---:|---:|---:|---:|
| Hexed | 0.5 | 609 | 32 | 0 | 0.12 |
| Hexed | 0.75 | 891 | 166 | 118 | 4.96 |
| Hexed | 1 | 1139 | 186 | 168 | 5.97 |
| F1 | 0.5 | 437 | 16 | 0 | 0.12 |
| F1 | 0.75 | 507 | 42 | 26 | 3.38 |
| F1 | 1 | 546 | 42 | 26 | 3.38 |
| Project Hail Mary | 1 | 673 | 14 | 7 | 0.10 |

Levels 0 and 0.25 stay at a 0.08–0.17-code floor in every window, as do all Project Hail Mary levels.
Choices over the 30 sampled frames:

| Limit (codes) | Constrained (Hexed/F1/PHM) | Mean / max amplitude cut vs level 1 (nits) | Equals largest contact-free level |
|---:|---|---:|---:|
| 0.5 | 8 (7/1/0) | 156.5 / 648.5 | 29/30 |
| 1 | 8 (7/1/0) | 145.7 / 648.5 | 30/30 |
| 2 | 7 (6/1/0) | 113.3 / 648.5 | 28/30 |
| 4 | 4 (4/0/0) | 54.0 / 648.5 | 24/30 |
| 8 | 0 | 0 / 0 | 22/30 |

The constrained optimum varies by content up to a 4-code limit. Material loss follows ceiling contact.
Every sampled loss above 0.5 codes but one occurs at a level where the formed frame touches the
1000-nit channel ceiling; the exception is 0.84 codes at Hexed PTS 121413, level 0.75. Looser limits
accept some contact frames with 1.5–1.7 codes of loss. The source-moment formula cannot predict
contact: Hexed PTS 116408 (formula 4.48) never touches the ceiling, while PTS 118410 (formula 1.46)
touches it at level 0.75.

Decision: B's premise holds, but near the measurement floor its teacher is a computable rule, the
largest endpoint whose formed frame does not touch the ceiling. A model trained on it can beat the
current analytic policies, but against an exact contact check it can only tie on quality and must
win on cost. Thirty sampled frames from three windows are pilot evidence, not a frozen target.
Evidence: `rc-v1/teacher-pilot/` (`report.json` SHA-256 `d4cc3a291262f96103e258bec3420e339fc1eb6e125885d41e6326ca2f495df8`).

The user approved the 1-code limit; the contact rule did not hold on unseen windows (below).

### Exact endpoint rules on unseen windows

Two registered evaluations: `rc-v1/contact-eval/` (protocol SHA-256 `2fd771da328e829252ee712ed4fb1858effd9d494754952af2b3c6641124695c`)
and `rc-v1/guard-eval/` (protocol `3149bdbb67acf0df95fc08d7df07a64ae1d910f9b3515cf44272fa4de8a3e705`). Both use the four
Candidate 01 windows outside the pilot (Ad Astra, Toy Story 5, 12 12 12 and VisionQuest, [32,48) s) at full Highlight
Expansion, H1000 and lossless reference delivery. Every 24th frame is scored with the pilot metric against the 1-code limit.
The contact rule lowers each frame's endpoint until the formed frame no longer touches the channel ceiling. The guard
rule lowers it until the reference delivery guard no longer acts. Both bisect from the source-analytic request to 1/32
of it in seven probe renders (`rc_candidate.py --avoid contact|guard`).

| Window | Policy | Mean amplitude (nits) | Guarded frames | Samples over 1 code (of 16) | Worst sampled loss (codes) |
|---|---|---:|---:|---:|---:|
| Ad Astra | analytic | 1278.0 | 31 | 0 | 0.16 |
| Ad Astra | contact | 1261.3 | 31 | 0 | 0.00 |
| Ad Astra | guard | 1254.0 | 0 | 0 | 0.00 |
| Toy Story 5 | analytic | 1268.6 | 159 | 5 | 3.65 |
| Toy Story 5 | contact | 1184.5 | 159 | 3 | 1.74 |
| Toy Story 5 | guard | 1135.0 | 0 | 0 | 0.17 |
| 12 12 12 | analytic | 1143.6 | 195 | 7 | 5.88 |
| 12 12 12 | contact | 974.4 | 195 | 2 | 1.65 |
| 12 12 12 | guard | 913.4 | 0 | 0 | 0.02 |
| VisionQuest | analytic | 1039.9 | 325 | 10 | 7.72 |
| VisionQuest | contact | 707.4 | 325 | 5 | 7.72 |
| VisionQuest | guard | 598.4 | 0 | 0 | 0.11 |

Every render stayed under the decoded H1000 cap (969.7–984.1-nit peaks). The contact rule fails on three windows.
Every sample it leaves over the limit still has guard action, at formed peaks of 952.6–1000 nits: below contact, but
where reconstruction overshoot crosses the guard's 970-nit target. VisionQuest frame 312 never touches the ceiling, so
its 7.72-code loss is unchanged. The guard rule passes on all 64 samples, at the 0.00–0.17-code floor, with no guarded
frame. Its search costs 249–295 s of renderer time per 16-s window, about six single renders.

Temporal diagnostic (no approved limit). Per-frame search raises within-shot steps: guard-rule p95 is 128–231 nits
of endpoint per frame against 2–243 for the analytic policy, with 42–63 steps over 50 nits per window. Holding each
shot at its lowest safe endpoint removes the steps but costs too much (VisionQuest mean endpoint 0.461 → 0.236).
The existing recovery law (`rc_temporal_response.recover`: immediate reductions, exponential recovery, cut reset)
never exceeds the safe endpoint. Offline on the planned endpoints:

| Recovery τ (s) | Mean endpoint, Ad Astra / Toy Story 5 / 12 12 12 / VisionQuest | Within-shot p95 step (nits) |
|---:|---|---:|
| 0 (per frame) | 0.967 / 0.875 / 0.705 / 0.461 | 128–231 |
| 0.25 | 0.942 / 0.850 / 0.662 / 0.433 | 41–81 |
| 0.5 | 0.928 / 0.831 / 0.634 / 0.421 | 24–48 |
| 1 | 0.911 / 0.806 / 0.600 / 0.406 | 14–30 |
| 2 | 0.892 / 0.778 / 0.569 / 0.389 | 8–20 |

Decision: the guard rule is an exact, non-learned controller that meets the approved limit on unseen windows. A learned
controller could add only the amplitude between it and the true 1-code boundary. The contact rule, which already exceeds
the limit on 10 of 64 samples, sits just 7–109 nits of mean amplitude above it. Under the contract that is no useful
learned authority for this target. Reports: `contact-eval/report.json` SHA-256 `b248c576aa0686730de621b7f1491b9601745f911ccc6268323993a46983a3ac`,
`guard-eval/report.json` `14e0fdc79ed997e2393638348ce7025710add66c913141ca7fd4b77265b331a3`.

**Next TODO (resolved 2026-11-25):** the user adopted the guard rule with 0.5 s recovery as the RC-v1 controller.

### Full-clip qualification of the guard-rule controller

Registered protocol `rc-v1/qualification/protocol.json` (schema rc-v1-qualification/1, SHA-256
`61a5500078820493991014e7c51f2b77b12e00e3df688fe027b5308e1ffdf327`; renderer `2b30e619…c53c73`; scripts at commit
`54dd1b47c7`). Four untouched, fully tagged BT.709 trailers run whole at full Highlight Expansion, plus Oak Street at
50%. The controller is amount × source-analytic capacity, lowered by the guard-free bisection, with immediate
reductions, 0.5 s recovery and cut reset. Settings: J1.6, H1000, chroma 1.25, PTW on at 0.25, protections on. The
baseline delivers the unlowered request through the same lossless reference path. Every 48th frame is scored with
the pilot metric against the 1-code limit. Wall time 6 h 22 min in serial 900-s jobs.

| Run | Frames (cuts) | Probes | Mean amplitude, controller / baseline (nits) | Samples over 1 code | Worst loss (codes) | Baseline guarded / contact frames | Within-shot p95 step (nits) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Dune: Part Two | 3600 (80) | 7 | 921 / 1109 | 0 / 21 of 75 | 0.19 / 9.46 | 921 / 889 | 41.3 / 14.8 |
| A Quiet Place: Day One | 2351 (28) | 8 | 904 / 1121 | 0 / 10 of 49 | 0.23 / 11.14 | 775 / 598 | 58.1 / 61.0 |
| The Cat in the Hat | 3524 (87) | 8 | 753 / 1013 | 0 / 29 of 74 | 0.42 / 5.73 | 1746 / 1454 | 41.5 / 15.4 |
| The End of Oak Street | 2286 (39) | 7 | 1099 / 1132 | 0 / 1 of 48 | 0.03 / 1.19 | 98 / 71 | 24.9 / 37.2 |
| Oak Street at 50% | 2286 (39) | 1 | 566 / 566 | 0 / 0 of 48 | 0.14 / 0.14 | 0 / 0 | 18.5 / 18.5 |

All four gates pass on every run. Coded-sample identity holds on every frame. Controller decoded peaks are
969.1–970.1 nits per channel and at most 963.4 nits Y. No delivered frame has guard action or ceiling contact,
searches converge within 8 probes, and every sample is within the limit (worst 0.42 codes). Report
`report.json` SHA-256 `cc55ff4a7c0d8561d7f2ae6008a67698dcaa3958a6ef672beb9fc91f2b1240a5`.

Report-only findings:
- Amplitude cost at full expansion: 3–26% less mean amplitude than the baseline; 24–75% of frames are unchanged.
  At 50%, Oak Street needs no lowering: one probe, identical to the baseline.
- Temporal: the controller adds 36, 40, 46, 2 and 0 within-shot steps over 100 nits beyond the baseline's, at most
  1.7% of within-shot transitions. The largest are one-frame immediate reductions of up to 649 nits where the baseline
  holds full expansion, e.g. Dune 02:19.973, 1297 → 648. No temporal tolerance is approved; these moments are listed
  for human review.
- Renderer time at full expansion: analysis 128–237 s, search 1510–2751 s, final delivery 251–517 s; 7–8 single
  delivery renders, 803–974 ms per frame, about 5× the baseline's analysis plus render.
- Colour (report-only; no colour gate): the controller changes no colour control, but colour follows the endpoint
  in two ways. PTW builds its white target from the frame amplitude, and clipping at the ceiling bleaches colour. On
  the 12 most-lowered captured frames per clip, formed highlight chromaticity differs from the baseline by median
  Δu′v′ 0.0000–0.0043 per clip (unchanged frames: exactly 0). Every pixel differing by more than 0.004 has a
  baseline channel at or above 0.97·H, and the controller is closer to the source colour in 94.7% (Dune) and
  99.4% (Cat in the Hat) of them, a median shift from the source of 0.013 against 0.040 and 0.001 against 0.007.

Review index with timestamps for each run: `rc-v1/qualification/REVIEW.md`. Human review (user, 2026-11-26): every
pair reviewed, no defects; contrast, luminance, colour and separation judged good. Its cost is not accepted for
shipping (user, 2026-11-26).

Controller stage resources on the frozen 53-frame Minecraft workload (`rc-v1/resources-controller/`, schema
rc-resources/3, protocol SHA-256 `6e384f99bb9c280c4ceea249a5806183e65e294b9cc1164c1db83a333a034c85`, summary
`6a7d0029b0e10ab769951a5af771e4de9ae0e685925a7a9b918561064e543344`; quiet GPU preflight, warm-up plus three repeats):

| Stage (mode) | Pipeline ms/frame, median | Process seconds | Sampled private (GiB) | GPU dedicated / shared (GiB) |
|---|---:|---:|---:|---:|
| Production render (`legacy`) | 48.6 | 2.9–4.3 | 1.46 | 1.01 / 0.16 |
| Source analysis (`rc_analysis`) | 60.8 | 3.4–3.5 | 1.47 | 0.99 / 0.16 |
| Search probe (`rc_reference`) | 84.2 | 12.9–14.3 | 1.50 | 1.02 / 0.16 |
| Final delivery with P010 hash (`rc_delivery`) | 99.3 | 15.2–15.4 | 1.49 | 1.02 / 0.16 |

Stages run as serial processes, so the controller's peak memory is one delivery render's. Analysis plus 7–8 probes
plus delivery is 750–834 ms/frame on this workload, consistent with the 803–974 ms/frame full-clip totals. The
current renderer is 4–8% slower than the `resources-reference-v3` build on the shared modes. Budgets remain
unresolved; these are characterization figures, not acceptance.

Archive: `rc-v1/qualification/archive.json` (schema rc-v1-archive/1, SHA-256
`bdccd6b863d8debefd623ee951d9e3fdaacce4e7afd6b4c337b4bb22ac3223f0`) pins the controller modules, renderer, timeline
and decoder binaries, sources, settings, commands, gate results and supported domain. Its file list
`archive-files.tsv` (`8f051e6435cdea856f8e14c6eba3a7d367893ad2a042695042323e72e5a11466`) hashes all 350 evidence
files, 117.0 GB, under `qualification/` and `resources-controller/`.

### Highlight Ceiling domain of the guard-rule controller

Registered evaluations `rc-v1/ceiling-eval-v2-h{500,750,1500,2000}/` (schema rc-contact-eval/3, scripts at commit
`f11720eca5`) run the adopted controller (guard rule, 0.5 s recovery) and the analytic baseline at full expansion on
the four guard-eval windows (Ad Astra, Toy Story 5, 12 12 12, VisionQuest; [32,48) s). Every 24th frame is scored
against the 1-code limit, 16 samples per window; delivery bounds are checked against each plan's ceiling. A first
H500 registration (`ceiling-eval-h500/`) stopped on a script bug before any guard measurement and is retained.
The analytic baseline's mean amplitude is 1040–1278 nits at every ceiling.

| Ceiling (nits) | Windows passing | Controller mean amplitude (nits) | Analytic samples over 1 code (of 16) | Controller worst loss (codes) | Controller decoded peak (nits) |
|---:|---|---:|---:|---:|---:|
| 500 | 3 of 4; VisionQuest unresolved | 494–925 | 5–16 | 0.052 | 485.1 |
| 750 | 4 of 4 | 371–1104 | 3–14 | 0.054 | 727.4 |
| 1500 | 4 of 4 | 830–1253 | 0–5 | 0.099 | 1454.0 |
| 2000 | 4 of 4 | 938–1278 | 0 | 0.171 | 1936.8 |

Every completed controller delivery has no guarded frame and no sample over the limit, with peaks under 0.97·H.
Searches take 7 probes, or 1 where nothing needs lowering (two windows at 2000). At 2000 nits saturated colours
still push the baseline to 1941.5 nits and 10–15 guarded frames on two windows.

VisionQuest at 500 nits is unresolved: the search stops after 13 probes with 12 frames still guarded at zero
expansion. Their formed peak is 241 nits, but the 4:2:0 reconstruction reaches the 485-nit guard target at saturated
edges (mean loss at most 0.0049 nits). An all-zero probe reproduces the same 12 frames
(`visionquest-zero-probe/probe.npz` SHA-256 `d4ebc5f057ac1f385661cabe3624c74761e39e05d3e4de93244eae5c1cdbbde8`), so
the guard action is intrinsic to zero-expansion delivery at this ceiling and outside the controller's authority.
The recorded outcome rules make that a hard failure.

Domain decision: at zero expansion the formed image does not reach the ceiling, so its reconstruction overshoot is
the same at every ceiling; on these windows the failure cannot recur from 750 nits up. RC-v1 supports Highlight
Ceiling 750–2000 nits (1250 and 1750 bracketed, not run); more saturated content can still trip the same failure
wherever 0.97·H falls below its zero-expansion reconstruction peak. 500 nits is unsupported under the original rule.
Revision approved on 2026-11-26 and evaluated in the next section: treat frames whose zero-expansion delivery already
needs the guard as constraint-limited, plan zero expansion there and judge them by the 1-code preservation gate.
Protocol SHA-256s: H500 `91934d18…cccc`, H750 `6e742984…9adb`, H1500 `dbc65adb…e527`,
H2000 `2c670350…ccc2`; reports: H750 `8547c2f7…9978`, H1500 `c0c077b2…9aa5`, H2000 `066243dd…1bbd`.

### 500-nit constraint-limited revision

Approved by the user on 2026-11-26 and implemented at commit `aff343e053`. The guard search is unchanged until every
frame still guarded sits at zero expansion; one all-zero probe then classifies them. Frames whose guard action
persists at zero are constraint-limited: planned at zero expansion and exempt from the guard-free condition, with
every frame of their span captured and scored against the 1-code limit. Hits that do not persist at zero remain a
hard failure. The full-clip protocol has no per-frame scoring and rejects constraint-limited frames.

Fresh evaluation `rc-v1/ceiling-eval-v3-h500/` (schema rc-contact-eval/4; protocol SHA-256 `e5aac283…2321`, dataset
`fresh-h500/dataset.json` `86042c82…d0e2`): full expansion at H500, guard rule with 0.5 s recovery against the
analytic baseline. Windows follow a rule fixed before any outcome: every untouched title with tagged BT.709
limited-range 4:2:0 SDR at least 1920 wide and 48 s long, at [32,48) and [80,96) s. Only Clayface, Spider-Man: Brand
New Day and Stick S2 qualify; the other eleven untouched titles lack the transfer tag the controller requires.
VisionQuest [32,48) s is rerun as the development case and is not independent evidence.

| Window | Role | Probes | Constraint-limited frames | Controller mean amplitude (nits) | Controller worst loss (codes) | Controller decoded peak (nits) | Analytic worst loss (codes) | Analytic samples over 1 code (of 16) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| VisionQuest [32,48) | development | 7 + zero | 12 | 174.3 | 1.087 | 485.0 | 15.56 | 16 |
| Clayface [32,48) | fresh | 7 + zero | 2 | 497.9 | 0.620 | 485.1 | 9.60 | 12 |
| Clayface [80,96) | fresh | 7 | 0 | 961.3 | 0.000 | 484.9 | 6.11 | 5 |
| Spider-Man [32,48) | fresh | 7 | 0 | 370.2 | 0.166 | 485.0 | 6.62 | 12 |
| Spider-Man [80,96) | fresh | 8 | 0 | 745.9 | 0.023 | 484.7 | 5.73 | 7 |
| Stick S2 [32,48) | fresh | 7 | 0 | 259.0 | 0.000 | 485.1 | 8.79 | 6 |
| Stick S2 [80,96) | fresh | 7 | 0 | 254.6 | 0.023 | 484.9 | 14.59 | 14 |

Registered result (report SHA-256 `ff3a0bc1…bcea`): the guard rule fails. Every search converges, and on the six
fresh windows the controller passes every gate: no sample over the limit, no guarded frame outside the limited set,
peaks within 0.97·H. Clayface [32,48) exercises the revision: 2 constraint-limited frames, each scored, worst
0.620 codes. The analytic baseline averages 975–1293 nits of amplitude and guards 131–383 frames per window.
VisionQuest fails: its 12 constraint-limited frames match the earlier all-zero probe, and the guard's action at
zero expansion loses 1.087 codes on one tile at frame 348 (0.921 at frame 346). No endpoint avoids it, so the
failure belongs to this content at this ceiling, not to the search.

Domain decision: 500 nits stays unsupported. The revision removes unresolved searches, but content like VisionQuest
cannot meet the 1-code gate at 500 nits under any amplitude. Supporting 500 would need a user decision on how such
content is handled. The revision leaves 750–2000 unchanged: no window there needed the zero probe.

### Native guard-rule controller

User decision 2026-11-26: cut the controller's cost; 500 stays unsupported. Commit `5e9a0dcd01` moves the guard-rule
search into the renderer. With `--rc-reference-delivery`, `--rc-guard-control 0.5` reads the plan's controls as
per-frame requests (amount × source-analytic capacity) and delivers in one pass:

- The search finds the highest point of the request/32 lattice at which the delivery guard would not act. It starts
  one point above the previous frame's safe level, steps by doubling strides until the boundary is bracketed, then
  bisects. The offline search spent a full-clip render per probe.
- A search attempt forms the frame and tests the guard's trigger: reconstruction maximum channel above 0.97·H, from
  one pack and reconstruction.
- The delivered value is `recover(previous, safe, dt, 0.5)`: immediate reductions, exponential recovery, reset at
  plan cuts. It runs the full 8-step guard and the unchanged mean-loss rule. A hit is repaired in request/64 steps; a
  hit at zero marks the frame constraint-limited. A delivered value equal to the last attempt reuses that formation.
- Decode, source analysis, cut detection and encoding run once per frame. Temporal state is parity ping-pong, so
  retries do not disturb later frames.

Characterization (not registered, `rc-v1/guard-control/`):

- Regression: with the option off, renderer `95fa632c…8e5a` reproduces the pinned `2b30e619…` bit for bit on the
  Ad Astra H1000 window: lossless delivery P010 (384 frames) `6494f43c…be42`, stage capture `20816ac1…8d81`, rows
  `16dff5ca…d522`, legacy CQ16 P010 (96 frames) `15aa67fe…2662`.
- Equivalence: against the registered offline controller (`ceiling-eval-v2-h750`, `-h1500`), seven of the eight
  windows match exactly in per-frame amplitude, guard frames (0), worst loss, decoded peak and within-shot steps.
  VisionQuest at 750 differs by 0.97 nits per frame on average (p95 step 25.2 vs 27.0). The trigger test disagrees
  with the mean rule only where the guard's rounding alone registers a loss: 1 of 3,429 guarded rows in the earlier
  evaluations (7.6e-6 nits, reconstruction peak 1451.2 under the 1455 target).

| Window | Formations per frame | Native ms/frame | Offline delivery ms/frame | Ratio |
|---|---:|---:|---:|---:|
| Ad Astra @1500 | 1.43 | 154.2 | 109.3 | 1.41 |
| Toy Story 5 @1500 | 1.60 | 171.9 | 138.4 | 1.24 |
| 12 12 12 @1500 | 2.28 | 178.3 | 126.9 | 1.41 |
| VisionQuest @1500 | 3.21 | 184.3 | 106.3 | 1.73 |
| Ad Astra @750 | 2.53 | 188.1 | 100.0 | 1.88 |
| Toy Story 5 @750 | 3.07 | 243.7 | 129.5 | 1.88 |
| 12 12 12 @750 | 3.03 | 249.0 | 124.8 | 2.00 |
| VisionQuest @750 | 3.54 | 211.6 | 107.4 | 1.97 |

Frame-loop time with stage capture every 24 frames in both renders. The offline controller spent 234–328 s searching
each 16-s window before its 48–64 s delivery.

Frozen resource workload (`rc-v1/resources-native`, rc-resources/4, summary SHA-256 `c7cecf92…542b`): Minecraft, 53
frames, every frame constrained, 4.47 formations per frame (max 11). `rc_control` median 235.6 ms/frame (range
227.7–250.6) against `rc_delivery` 98.3 (98.1–102.3); about 40 ms per extra formation. Peak private 1.61 GB, working
set 389 MB and GPU committed 1.27 GB are unchanged.

Profile (Nsight Systems, 12 12 12 at 750, 3.03 formations per frame): 121.7 ms of GPU kernels per frame, GPU busy for
79% of the kernel span. A formation costs about 25 ms of kernels, 9.7 ms of it in the scene-white histograms; the
8-step guard costs about 19 ms per delivered frame; 175 device allocations per frame are freed synchronously. Two
reductions were tried and reverted: 32×8 histogram shards ran slower (the walk did not speed up and the serial merge
grew from 20 to 591 µs), and Halide's device-allocation reuse did not take effect (allocation and free counts
unchanged).

Replaying the native search against each frame's offline safe level predicts 1.46–2.82 formations per frame on the
qualification clips. Constrained frames take 3–5; frames recovering toward a rising request take 2. The stride
schedule barely matters (±0.05).

Registered qualification `rc-v1/qualification-native/` (schema rc-v1-qualification/2, protocol SHA-256
`760eff58…23cd`, renderer `95fa632c…8e5a`, report `bfffef25…b1a1`): same five full-clip runs, intent, capture every
48 frames and gates as the offline qualification. **Every gate passes on every run**: delivery, guard-free (no
delivered frame with guard action, ceiling contact or constraint limit) and 1-code preservation.

| Run | Controller mean amplitude (offline) | Baseline | Worst loss (codes) | Baseline samples over 1 code | Formations per frame, mean / max | Renderer s, analysis + delivery (offline incl. search) | × baseline render (offline) |
|---|---:|---:|---:|---:|---|---:|---:|
| Dune: Part Two @1.0 | 921.0 (921.0) | 1109.0 | 0.191 | 21 of 75 | 2.07 / 11 | 916 (3505) | 1.68 (8.08) |
| A Quiet Place: Day One @1.0 | 903.9 (903.9) | 1120.7 | 0.227 | 10 of 49 | 2.74 / 11 | 663 (1888) | 1.81 (8.03) |
| The Cat in the Hat @1.0 | 753.5 (753.5) | 1013.5 | 0.415 | 29 of 74 | 2.82 / 11 | 1006 (2877) | 2.26 (7.74) |
| The End of Oak Street @1.0 | 1098.5 (1098.5) | 1132.3 | 0.032 | 1 of 48 | 1.55 / 7 | 514 (1968) | 1.54 (7.12) |
| The End of Oak Street @0.5 | 554.9 (566.3) | 566.3 | 0.140 | 0 of 48 | 1.46 / 7 | 624 (661) | 1.90 (2.35) |

The last column divides the controller's renderer time by the same qualification's analytic baseline delivery
render. Over the five runs the controller takes 3,723 s against 10,899 s offline: **1.85× one delivery render
instead of 6.82×** (7.1–8.1× at full expansion). The controlled delivery alone runs 1.14–1.69× its baseline render.
Formation counts match the replay prediction. The longest render, The Cat in the Hat, took 754 s of the 840 s
render timeout. Long clips validate in a second bounded job, as `deliver` resumes after a completed render.

Delivered amplitude matches the offline controller frame for frame on Dune, A Quiet Place and Oak Street at 1.0.
The Cat in the Hat differs on 3 of 3,524 frames (largest 37.3 nits): the offline search judged frames 2202 and 2743
under its probe renders' histories, which reach each frame through the temporal state. The native search judges
each frame after the frames actually delivered. Oak Street at 0.5 lowers no frame. The offline search returned the
raw request when nothing in a clip was lowered, skipping the recovery envelope, so its controller equalled the
baseline. The native controller applies the envelope to every frame, as the offline controller did on every clip
with a lowered frame: 699 frames recover after request drops, mean amplitude 554.9 instead of 566.3 nits, within-shot
p95 step 12.3 instead of 18.5 (max 552 in both).
