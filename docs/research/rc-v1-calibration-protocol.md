# RC-v1 bounded calibration protocol

Status: phase 2 execution protocol, recorded before new calibration renders. User delegated technical
execution through the evidence gates; no preference fitting or held-out target search. Teacher
selection and dataset generation remain phase 3, after a feasible numerical contract exists.

## Scope and stop conditions

Use `rc-native-v1`, explicit PTW, fixed source budget1.6 and endpoint/detail authority. Source-only
analysis followed by deterministic cut/flash plan replay. No temporal labels from unplanned renders.
Synthetic sources use declared BT.709 V^2.4 and exact recipes; natural windows are selected from the
existing inventory before any new render. All calibration titles are excluded from future unseen
qualification. Retained human review labels are never read as teacher targets.

Bound first pass: two natural source windows (Minecraft80.5s and Hunger Games17.27s, already used for
white regression), each0.5s, plus one 16-frame synthetic test pattern and the face fixture from phase1.
These known calibration windows are not single-shot assumptions; native timeline handles boundaries.
Use 1920-wide native geometry for natural calibration and640-wide synthetic characterization; source
file hashes, exact decoded PTS/crop/timebase and timeline are pinned in the generated manifest.
Reserve all other titles from these two source families until phase3 split selection. No claim that
this bounded set is a representative qualification population.

Freeze initial sweeps:

- Amount u=0,.25,.5,.75,1 at chroma1.25, PTW On/.25, H1000, both protections On.
- Joint internal grid endpoint203/527.25/851.5/1175.75/1500 and JD4target1/1.3/1.6, fixed budget.
  This measures available authority; it is not a teacher or a slider mapping.
- Chroma1/1.25/1.5 with PTW Off/On0/On.25/On1 on meaningful neutral/pale/dark fixtures.
- H500/1000/2000 with bright neutral and saturated-edge content; validate binding versus loose caps.
- Temporal occupancy/flash/fade sequences and exact reset/preroll replay; per-frame metrics, not a
  single shot average. The native three-frame histogram-return rule is an explicit baseline, not
  ground-truth cut labels on natural footage.

## Measurements

Reference: same pinned renderer/features/skin policy and sourcewindow; D>J>V at endpoint1500,
JD4target1.6/localcap3.5, chroma1.25/PTW.25, H1000. Retain actual kernel amplitude and moments.
Reference expansion E_R=A_R*yR^5 before ceiling/allocation. The candidate law is additive u*E_R,
with existing y^5 eligibility. A=0 defines only formation zero; check full-chain zero separately.

Sample float source, post-D/J and final output at explicit frame indices. Regions are fixed from
source/reference, never the candidate: encoded source shadows<.2, midtones .35–.75, highlights>.85
for continuity with retained measurements, alongside continuous y^5-weighted metrics and full-image
errors. Diffuse/neutral fixture patches have exact labels; natural diffuse classification is not
asserted. Report support counts/undefined metrics, signed/absolute drift, expansion error, area and
quantiles, local luminance/PQ contrast, chromatic-core hue/chroma and constraint status separately.
No single aesthetic utility score. Halo/banding remain diagnostic only.

Encoded proof: decode actual native HEVC Main10 output with declared BT.2020 NCL limited-range,
chroma reconstruction and PQ; compute linear RGB and Y maxima and excursions. Metadata is checked
separately. Any decoded violation blocks the supported ceiling claim. Characterize guard/headroom
options before changing renderer behaviour; never select a tolerance just to accept overshoot.

Numerical parity gates from phase1 are implementation checks, not quality tolerances. Determine
response/structure/drift tolerances from calibration controls and documented numerical noise before
held-out qualification. If scalar endpoint/detail cannot meet the law, record infeasibility; do not
invent labels or silently substitute a replacement tone mapper.

## Resources and provenance

Serial media I/O; generated files now belong on G:/scene-director-artifacts, following the user's
2026-11-17 C: space-recovery request. The existing cmake-build-director path is retained through an
NTFS junction to the relocated generated tree. Preserve historical protocol/settings/hash records
without rewriting their paths. Remove only owned regenerable intermediates after measurement and
refuse runs below2GiB free on the actual destination volume. The earlier derived-files-on-C: rule
is superseded; the source checkout remains on C:.
Use the Windows Job runner with at most768MiB process-tree commit for ordinary investigation and
the separately recorded2GiB natural NVDEC envelope only where the source profile requires it.
Resource characterization must record competing GPU load and require >=4GiB available host memory.
The first preflights were skipped for measured GPU activity; an arbitrary occupied-VRAM cutoff is
not itself evidence of contention on a desktop GPU. A quiet, stable preflight and time-matched
repeats are required before timing, with warm-up and complete host/device accounting. Quota-limited
timings remain diagnostics, never throughput qualification.

## Gate review

Before phase3, decide from results: usable response law and zero semantics; identifiable useful
model authority; supported H/encoded profile; temporal policy; startup default; numerical and
resource gates. Compare fixed v4 and simple analytic policy. Failure of useful learned authority
is a real negative result, not permission to fit redundant controls. Review the active GOAL and
historical joint-stage/quality-versus-cost principles again at the phase boundary.

## Encoding repair v2 — bounded experiment, not a selected delivery profile

Before further guard evaluation, validate physical-unit quality metrics, unchanged feasible colours,
RGB-ray preservation at attenuation1, intervention locality and the left-pack impulse lattice.
Compare native hpos0/vpos128 reconstruction with the declared FFmpeg decoder on deterministic
saturated-edge/border fixtures at500/1000/2000nits. Retain the existing mean0.1/max1 PQ-code
approximation gate. Process deadlines are operational bounds, not numerical tolerances.

Then characterize the isolated corrected packer and guard on the entire pinned53-frame Minecraft
calibration window. Fix eight correction steps, radius12, target0.97H and attenuation1 before
evaluation. The3% reserve is a candidate, not a qualified compression margin. Encode a no-guard
baseline with the same corrected left packer and identical codec settings to isolate guard loss.
Require both automatic and explicit-left decoded counts/caps; record source and binary identities,
PTS, linear-nits drift, source-supported chroma retention and uncompensated temporal residuals.
Do not retune this candidate within the run. A failure remains a failure, not a reason to change H.

Only if those bounds hold may full-title/expanded-source coverage and resource qualification follow.
The53-frame window is not a full-title qualification. No production renderer/default is changed by
the diagnostic profile, and no teacher/training phase follows before all Gate2 requirements pass.

## Timestamp-based temporal response characterization

Historical `mean_amplitude_shortfall` is frame-weighted amplitude MAE, not signed shortfall or image
luminance loss. Shot-min includes future frames and the flash. The2%-per-frame rule also has an
absorbing zero state and changes recovery speed with frame rate; neither policy is selected.
Correct these interpretations without modifying retained results or renderer-white constants.

The next calibration-only synthetic sequence lasts22seconds: base0.16, highlight occupancy0.5–1s,
known flash1–7/6s, static return until11.5s, cut to black11.5–12s, then zero-to-supported recovery
without a cut through22s. Known flags are supplied explicitly; this is not a natural cut-detector
accuracy test. Source pixels are measured after actual decoding, not assumed equal to the recipe.

Compare unsmoothed desired amplitude with one-sided elapsed-time exponential recovery at candidate
tau0.1/0.5/2seconds. Reset and downward feasible changes apply immediately; upward state follows
`a += (1-exp(-dt/tau))*(desired-a)`. Renderer budget/cap guards remain authoritative. Flash holds
renderer white only; amplitude uses its explicit feasible reduction/recovery semantics. None of
these time constants is selected by being tested, and smoothing does not redefine the target.

Hold all direct controls and JD4target1.6 fixed. Measure each candidate's actual pre-ceiling spatial
expansion field against the fixed-reference field, positive shortfall and overshoot separately,
duration-weighted field MAE, decoded source-mapping residual in a fixed background region, event
entry/return rows, non-event increments and all-frame caps through the lossless reference profile.
Keep zero-support ratios undefined. Exercise regular12/24fps and alternating half/one-and-a-half
frame intervals with the same physical event schedule; record actual PTS/durations and reject
missing/nonpositive durations. Full-title temporal/preservation gates and numerical limits remain
open until results justify a reviewed policy.

The three declared cadence experiments completed (24fps,12fps and alternating intervals at24fps
average). All decoded caps held. Every positive tau increased duration-weighted spatial field
error and introduced the same0.408427nit decoded background increment during static post-flash
content. The unsmoothed candidate has no non-event increment, but still has the mandatory
occupancy-entry change of-0.408427nits; excluded events must not be hidden by the nonevent maximum.
The repeated step corresponds to a roughly one-ten-bit-code packing/reconstruction transition;
lossless encoding does not remove pre-encode quantization. No perceptual acceptance is inferred.

Carry forward no additional amplitude smoothing as the first-RC candidate. No positive recovery
time is justified by these results. Source-history timestamps, native budget/cap reductions,
renderer-white per-frame constants and reset semantics remain unchanged. Gradual occupancy/fades,
separate occupancy exit/flash events, other intents/H and natural/learned-controller dynamics remain
necessary before numerical temporal qualification. Do not treat candidate selection as Gate2 pass.

Correction to the experiment description: black frames have zero expansion support, but the native
amplitude diagnostic remains1297; the black-to-visible segment tests zero-support handling, not
recovery of amplitude state from zero. The pure recovery helper separately passed a zero-state
boundary check. At a detected upward change, the exponential experiment applies the newly observed
desired value over the preceding interval; cadence-dependent event samples are therefore expected,
not proof of exact event-aligned invariance. Neither limitation changes the target-field comparison.
Evidence: `phase2/temporal-response-24-r3/`, `temporal-response-12/`, `temporal-response-variable/`.

## Coupled endpoint/detail authority discrimination

`N=203+u*A_R` is exact only for a frozen post-J field. Native JD4 receives N and H: endpoint enters
both provisional and final amplitude solves (`sa_detail_jd4.cpp:112,215`), while N-dependent tone
slopes and H-dependent headroom enter its gains (`:46–61,189,218`). Holding `g_star=1.6` therefore
does not guarantee the reference field when N/H changes. Reusing actual-J moments solves actual
amplitude, not the counterfactual reference at N1500/J1.6/H1000. Do not falsely certify the simple
mapping as exact, or infer that either learned head is redundant solely from that algebra.

Before running the proposed coarse grid, the resolution review found that amplitude multipliers
0.8/1/1.2 imply5–10% reference-field spacing at u0.25/0.5 in the frozen-field subproblem, versus
reported analytic residuals near0.02–0.13%. Such spacing cannot exclude a useful local J correction.
Replace that unrun grid with a calibration-only local envelope on the declared face/pattern/Minecraft
windows: u0.25/0.5, H1000, unchanged direct settings/state, amplitude multipliers
0.996/0.998/1/1.002/1.004 and J targets1.56/1.58/1.6. Replay both actual intermediate-amount analytic
operating points as well as the full-amount reference. Compare fixed-J and joint envelopes at the
same N resolution; keep all cases rather than emitting selected control labels.

Use paired N perturbations and inward J perturbations to report field-response directions and
their refinement changes at each sampled frame. Record the J component orthogonal to N response,
binding constraints and exact repeat residuals. A zero/unstable response or unresolved numerical
uncertainty is inconclusive, not proof of head redundancy. This finite-step experiment does not
claim an infinitesimal derivative or a global optimum. Preserve float capture/log precision limits.
Record every sixth frame's spatial MAE/max error and source-fixed drift/detail/chroma diagnostics,
all-frame explicit-left delivered bounds, and quota-limited native timing as diagnostic only.
No held-out title is used or tuned; sampled fields do not establish worst-frame response limits.

This tests nonredundant numerical control response, not learned usefulness or a desirable detail/noise
tradeoff. No head is selected/removed and no teacher is chosen from field-error improvement alone.
Qualified preservation/temporal criteria and an efficient matched analytic/numerical controller
remain necessary. A cost claim must include source features/history/inference and reuse genuinely
shared reference work; it cannot manufacture savings by duplicating the analytic baseline.

## Gradual-source and joint-trajectory temporal amendment

Use a separate18-second320x180 synthetic fixture at12/24fps and alternating24fps-average timestamps.
Keep chroma1.25/PTWOn.25/H1000/protectionsOn. Occupancy rises over1–2s, holds to2.5s and falls
over2.5–3.5s; a flash at4.5–4.6667s is separated from occupancy exit. Fade the source to black over
5–6s, hold black to6.5s, then cut/reset back to the textured scene. Fixed spatial texture gives J
nontrivial support. Over7–8.5s, ramp the internal endpoint-amplitude multiplier1→0.9 and J1.6→1.3;
hold to9s, return over9–10.5s, then hold. This forced operating-point trajectory is a stress probe,
not a selected controller, calibrated amount law or teacher. The requested amount stays1.

Retain the fixed N1500/J1.6 reference expansion target. Compare additional amplitude recovery
times0/0.1/0.5/2s on the same J trajectory, with immediate reductions and cut resets. Record every
frame, actual rational timestamp and duration. Separately measure error versus the fixed expansion
target and versus the actual unsmoothed joint baseline. Report source-mapping residual, matched
background residual, its physical-time rate, event/nonevent increments, all-frame delivered bounds
and static-tail behaviour. Do not reinterpret a source change as controller-only flicker, or assume
unchanged per-frame white/face state implies exact cross-cadence invariance.

Technical noninferiority, where claimed, means no extra residual drift/error relative to the matched
baseline beyond a separately justified numerical uncertainty. Repeated native replay and source/
PTS identity provide measurement controls, not a perceptual tolerance. Existing reset/checkpoint
unit evidence remains separate from full-clip reconstruction; a synthetic replay does not certify
natural cuts. No observed maximum becomes an allowed-loss budget, and guard attenuation still
requires explicit preservation justification rather than merely satisfying the hard cap.

## Source-moment analytic baseline screen

Before claiming that learning saves reference computation, screen the cheap source-only candidate
`A_source=min(1297,0.6*203*m1_source/m5_source)` on already-declared calibration observations,
with zero expansion support when m5 is zero. Source m1/m5 are already model-history inputs. Compare
to native reference amplitude without fitting coefficients. The logged formation m5 is post-PTW,
not a separate exact post-J reduction. Therefore `abs(A_source-A_R)*m5_formation` is an amplitude-only
proxy on that fixed field, not the actual coupled renderer error or an exact measurement of u*E_R.
Record support, quantiles and maxima over the complete calibration title. It can identify whether a
native baseline comparison is needed; it cannot establish operating-point fidelity, choose teacher
labels or prove learned cost savings. White/PTW luminance identity is algebraic, not bit-exact parity.

The existing unplanned analysis already executes reference-default D>J>V and records amplitude/
formation moments; the planned reference explicitly supplies them too. A fair analytic comparator
can reuse those values. Do not charge a duplicate full reference render/encode as controller cost.
A future source-analysis-only path could omit counterfactual J/moments, but that saving must be
measured with common decode/D/delivery work shared, evidence I/O separated and actual model/source
feature cost included. Current resource runs do not isolate that branch or establish learned savings.

## Predictor dependency boundary

For expansion-field error alone, existing native maths gives genuine operating-point dependence on
current source, amount and requested H. J and the reference amplitude are frame-local. Chroma,
PTW and protection settings affect direct downstream processing; their inclusion in the external
intent contract does not by itself justify learned dependence of N/J. Qualified delivered colour/
structure constraints could establish such dependence. PTW preserves Y algebraically, so its tiny
floating-point changes to logged formation moments are not a meaningful learning objective.

Current source m1/m5 remain useful information despite residing in `source_history_v1`. Prior moments,
shot age, interval and flash/history flags need a justified temporal objective to earn predictor
conditioning; their role in native ShotWhite/reset/seek state does not automatically supply one.
If later evidence establishes an unused field or J head, revise only the versioned predictor schema
and authority explicitly. Preserve all approved external controls, direct mappings, renderer temporal
state and zero-amount policy. No field or head is selected or removed by this dependency inspection.

## Intermediate ceiling calibration points

Extend the already-declared16-frame face and53-frame Minecraft windows to H750/1250/1500/1750,
retaining N1500/J1.6, amount1 and all direct settings. Use the unchanged native lossless-left profile,
exact coded-sample identity, explicit-left decoded channel/Y bounds and metadata checks. These points
supplement H500/1000/2000 and the whole-title H1000 pass; they are not a mathematical proof over every
real-valued H or a preservation/cost acceptance. Record binding and legitimate loose-ceiling no-ops.

## Native source-only versus reference-moment baseline

On the same declared face/pattern/Minecraft windows, compare N=203+u*A_source against N=203+u*A_R
at u0.25/0.5, J1.6/H1000 and unchanged direct settings/state. Generate one fixed reference solely for
target measurement, then retain every candidate result. Use the source-only formula above without
fitting coefficients. Report sampled actual post-J expansion-field error, source-fixed colour/detail
diagnostics and all-frame explicit-left caps. Native timing remains diagnostic, not an optimized
controller benchmark. This comparison cannot select a teacher, head or trained architecture.

The final review keeps four obligations separate: agreement with the declared expansion law;
absolute and incremental preservation through guard/4:2:0; controller-induced temporal residual;
and a useful quality/cost advantage over both analytic baselines. Code-resolution diagnostics may
describe numerical scale but do not establish visibility, acceptable highlight loss or a worthwhile
model. Do not reuse the reconstruction-model0.1mean/1max PQ-code gate as an aesthetic or model gate.
If the analytic policies are already adequate, tightening tolerances until a model appears necessary
would manufacture its purpose. Report that decision boundary explicitly rather than generating labels.

## Approved quality measurement panel

The user approved the quality-contract structure and one bounded panel, not numerical thresholds or
training. `phase2/preservation-panel/manifest.json` fixes retained face/Minecraft stage samples,
missing pattern u0.5 reference/source/fixed-J1.56 captures and whole-title worst-loss frames2566–2568.
The latter replay original process state; no nearest-cut face-state equivalence is assumed.
No broad N/J grid or held-out footage is used. The fixed-J point is a declared diagnostic comparator,
not a newly selected teacher or production default. Prior protection/intent fixtures remain evidence;
this panel does not repeat their Cartesian combinations.

`rc-preservation/1` uses absolute-nits RGB inputs, fixed original-source supports, explicit black
chromaticity undefinedness and separate darkened/bright-neutralized counts. Per-pixel chroma-ratio
errors retain denominator exclusions; hue-only surviving pixels cannot hide lost support. Structural
gain is paired with residual/orthogonal error and fixed-patch contrast. Natural grain/noise semantics
are not inferred from high-pass energy. Temporal transport currently supports declared integer
translation and static identity, not subpixel or natural optical flow. Initial/cut differences are
undefined with a reason; flash events remain records. All quality thresholds remain unresolved.

Eight deterministic counterexamples and five invalid-input cases passed `rc_preservation_check.py`:
signed cancellation, lost colour support, ratio-of-means concealment, gain-only cheating, localized
flattening, signal deletion masquerading as denoising, known motion/unequal time and shared420 damage.
The1e-6PQ-code synthetic arithmetic tolerance is not a preservation budget. Existing RC measurement
callers migrate to the new versioned quantities; historical JSON is not rewritten or relabelled.

The numerical review added `rc-preservation/2`: subtract a fixed patch sample before standard
deviation so an exactly constant patch has exactly zero contrast and an undefined contrast ratio.
No near-flat threshold is introduced. Delivery attribution remains separate from source-relative
colour/structure diagnostics, which include intentional tone/chroma/PTW changes and are not automatic
defects. Pattern source/fixed-J policies also compare native and delivered stages against matched
analytic policies, with separate uncompensated sampled temporal residuals. Thus common pre-guard
formation damage is exposed without mislabelling delivery-only accounting as complete preservation.

Schema2 validation passes ten counterexamples and five invalid inputs, including exactly constant
versus genuinely near-flat contrast and pre-guard isoluminant colour loss. The first schema2 job
reached its120s deadline and reported unconfirmed process termination; a subsequent process safety
inspection found no surviving relevant children. An instrumented diagnostic then completed in2.45s
without a stalled stack and wrote `metric-validation-v2-diagnostic.json`. Cause remains unresolved;
the timeout is retained, not relabelled. The concurrent first pattern capture also timed out before
native output; its protocol/plan remain in `capture-pattern-timeout/`. The worst capture never started
in that failed sequence. Resumption keeps the same declared cases and bounded serial execution.

The second pattern startup also timed out before native output. A direct bounded native invocation
then completed the same planned reference capture in1.44s. Invalid-option subprocess launch and the
remaining source-policy capture with stack diagnostics succeeded; no stalled stack was produced.
The final fixed-J capture completed, and all three cases now have three exact-PTS stage samples.
Both analytic-policy observation streams exactly match their retained records. Recovery receipts
record the launch mechanisms; startup-stall cause remains unresolved, not attributed to the renderer
or silently removed from evidence. Worst-frame acquisition follows separately with full original state.

The user-requested generated-tree relocation to G: interrupted the face stage panel after frames0/6
completed; their result and encoded-file identities remain retained. The declared frame12 is measured
separately using `--samples 2` in a fresh directory. This option permits only an ordered subset of a
case's declared capture indices, not new content or control settings. Consolidation must check the
union for complete, nonoverlapping panel coverage and restore the sampled temporal interval across
the split from the retained decoded frames; an isolated tail's initial-frame record is not a zero
temporal-error result. Remaining cases use the unchanged complete declared sample lists on G:.

The fixed-J pattern panel also resumed only its missing final sample. Report consolidation preserves
per-sample signed/absolute/tail statistics and labels stage summaries nonadditive; nonlinear MAE,
percentiles and contrast losses cannot be summed to attribute total damage. Worst whole-image and
source-highlight-containing tiles are separate, with support/tile counts and undefined flat-reference
ratios retained. Added contrast on a flat tile is reported, not automatically useful detail or noise.
Split and unsplit sampled temporal records include previous PTS, elapsed time, rate, residual and
initial/cut reasons. Natural motion remains unqualified. Eighteen case-sample measurements are not
eighteen distinct source frames or full-clip preservation. Reconstructed intervals bind all executed
helper/decoder identities while retaining original fragment producer hashes. Hard caps/identity and
unresolved quality limits remain separate outcomes.

## Proposed test: when is a local contrast regression acceptable?

Design only. The existing guard remains the reference. Candidate A's three Minecraft frames
motivated the question; exclude them, their title and their measurements from limit selection
and the independent decision set. Do not round the observed 0.987 PQ-code regression to a limit
of one code. A PQ-code change in tile standard deviation is not a pixel code error or a JND.

1. **Set limits independently.** On separate known-signal HDR patches and sequences, vary contrast
   at fixed mean luminance, edge scale, texture, colour and duration, including added contrast on
   flat regions. Cross bright/diffuse and static/moving conditions. Include exact repeats, null
   changes and clearly damaged controls. Use these to check metric sensitivity and repeatability;
   arithmetic repeatability alone cannot define acceptable damage. If a visibility-based margin
   is wanted, separately approve a masked reference-versus-perturbed detection test with declared
   display, viewing distance, adaptation, observer count and uncertainty rule. Do not ask which
   render is preferred. Detection is evidence for review, not by itself permission to lose detail.
   Without independent support and explicit approval, the allowable additional loss stays zero.
2. **Freeze before evaluating A.** Register distinct calibration and evaluation titles, full windows
   and PTS, source-defined luminance/texture strata, 64×64 tiles (including partial borders), minimum
   support and cut handling. Include binding and nonbinding ceilings. Lock renderer, guard binaries,
   source/settings/state, packer, lossless codec and explicit-left decoder by identity. Predeclare a
   maximum local regression, affected-area and duration limits, a minimum worthwhile gain, and
   colour, temporal and resource vetoes. Specify units and uncertainty for each. No threshold is
   assigned here; do not consume held-out model qualification titles to choose one.
3. **Measure matched differences.** For each tile let F, B and A be PQ-luminance standard deviations
   of the same formed, baseline-delivered and candidate-delivered pixels. Local regression is
   `max(0, |A-F| - |B-F|)` in PQ codes, so added contrast on a flat tile counts and a correction of
   excess contrast is not mislabeled as damage. For the benefit measure compute the baseline and
   candidate worst contrast shortfalls `max_tiles,frames(max(0,F-delivered))` separately per window;
   subtract candidate from baseline. The worst tile may move. Report the location of each extreme,
   whole-tile and source-highlight support counts, area with added error and its persistence in
   seconds. Do not infer object tracking from fixed screen tiles. Report nonbinding windows separately:
   they test non-regression, not minimum benefit. Keep linear-nit peak/area errors, lost chromatic
   support, eligible hue errors, temporal residuals across valid PTS intervals and cost alongside.
4. **Decide without averaging away failure.** First reject any nonfinite/negative output, decoded
   RGB/Y above H, coded-sample mismatch or incorrect signalling. Reject a quality claim if any
   registered veto or absolute preservation limit fails, even when contrast improves elsewhere.
   Require the upper uncertainty bound for local regression to stay within its approved margin and
   the lower bound for worst-loss reduction to reach its approved minimum on binding windows.
   Use titles as independent units for any population claim, not tiles or adjacent frames;
   insufficient independent titles, missing support or unresolved uncertainty means inconclusive.
   Publish per-window failures as well as aggregate results. A pass would justify a separate
   qualification review, not a renderer swap or training authorization.

### Independent known-signal calibration, registered before execution

Use fresh synthetic RGB in linear BT.2020 nits, not Candidate A, its renderer outputs, Minecraft,
the sealed review or reserved titles. The other declared natural calibration source lacks a pinned
transfer and is ineligible. Cross mean Y {30,203,600} nits, neutral/tinted fixed chromaticity,
checker half-period {2,16} pixels, and a textured decrement, textured increment or flat added
texture. Each site is a 64×64 tile. Inject PQ-luminance standard-deviation changes d={0,1/8,1/2,2,8}
codes; these are stimulus amplitudes, not acceptance margins. Adjust the two linear-nit levels to
keep the arithmetic mean Y fixed. In each two-tile pair the synthetic baseline loses 2d contrast
from a 20-code reference on tile 1; the alternative restores it but introduces d absolute contrast
error on tile 2. Float truth is d for regression; pair-wise worst shortfall improves by d for
the textured decrement and 2d for the increment or flat addition. Measure delivered responses rather than
assuming those doses survive packing. No new guard or natural render in this calibration.

Use seven 24 Hz frames (horizontal offsets 0,0,0,1,2,3,4; active 0,1,1,1,0,1,0), including an
exact repeat, a three-frame intervention and a single-frame pulse. Compare all three streams at
the same coordinates and time. Pin native packer, lossless SDK encoder/explicit-left decoder and
libraries; verify exact coded samples, decoded finite/nonnegative H1000 bounds, and decoded repeat
identity. Report null, signed response, finite delivery bias and recovery of the large positive
controls; do not reinterpret deterministic quantization as statistical noise. This tests metric
sensitivity; neither synthetic contrast recovery nor exact repeatability defines a visibility or
minimum worthwhile quality threshold.

### Chroma-locked luma restoration trial

Retain the existing guarded P010 chroma plane and packed Y' as the safe baseline. Test one
alternative per pixel: restore its unguarded packed Y' with that same guarded chroma. Use a
full-resolution explicit-left uncompressed reconstruction to accept only upward restorations
within the existing 970-nit working target, no worse in absolute linear R/G/B and Y error versus
formed RGB. Keep the baseline for all other pixels. On the fixed 64×64 lattice veto a whole tile
if this blend worsens absolute PQ-luminance contrast error. No learned component, adjustable
margin, temporal lookahead, encode retries or post-result retuning. This is an offline delivery
diagnostic; baseline and alternative reconstruction are costs, not free runtime inputs.

On the retained triplet require final named lossless/explicit-left decode to reproduce the selected
RGB exactly (tests the independent-luma assumption), exact native coded samples, correct tags,
H1000, zero additional tile contrast error, improvement in the motivating tile and no worse worst
Y error. Check source-supported colour loss/hue, structure residual and both PTS-interval residual
steps independently; report any regression, not just the selected metrics. A triplet pass is not
full-title, arbitrary-player, temporal or cost qualification. No other source or model work.

### Fantastic Four independent film window

Assign *The Fantastic Four: First Steps* (2025), including alternate encodes and overlapping
trailer footage, to calibration only. Exclude this title family from unseen evaluation. Do not
modify earlier hash-bound manifests. Compare first SDR frames at 600, 1200 and 1800 s using
downsampled source luma only; choose the greatest mean horizontal gradient on bright pixels
weighted by their frame fraction (earliest tie). No HDR output participates in selection.
Use a short video-only stream-copy excerpt starting at a random-access point around the selected
time, with local state initialized at excerpt start. Pin source and excerpt identities and report
the actual PTS span; not a whole-film preroll equivalence test. Validate the existing lossless
explicit-left H1000 guard at 1920 output width, not either experimental guard. Report all-frame
sample identity, decoded RGB/Y peaks, signalling and guard intervention, not a perceptual pass.

### Bright-window 720-frame check

Calibration only: Hexed trailer, F1 trailer #2 and Project Hail Mary trailer 3 (reserve title
families including overlapping footage from unseen qualification). Score every presentation frame
of each complete SDR clip after its inventory crop and area resize to 160×90 full-range gray.
Score = frame mean of max(Y′8−204,0); use earliest highest sum over 240 consecutive frames.
This ranks sustained bright area and intensity, not peak HDR output. Freeze selected PTS before
native delivery. Use clip-local state and planned cut/flash replay. At H1000 require all 720
frames, native P010 identity, matched timestamps, correct HDR tags and no decoded RGB/Y overshoot
under the named explicit-left decoder. No window changes on failure. Pass closes this guard
stress check, not qualification of all ceiling values, players or model behaviour.

### Controlled temporal jitter probe

96 frames at 24 Hz. Hold a neutral patch chart still through frame 47, then translate the entire
chart two pixels right per frame with wrap. Verify the decoded SDR luma against the recipe. Fix
intent, JD4 and H1000. Compare a constant normalized endpoint 0.4 against the same plan with
alternating ±0.03 endpoint perturbations at frames 24–39 and 72–87 inclusive. All other frames
are null controls. Use the same source timeline for both; do not include cut, motion onset or
perturbation entry/exit in within-block step summaries. On common visible support compare changes
in the candidate-minus-control decoded Y residual, aligned by the known displacement. Also report
unaligned steps, achieved amplitude, steady control steps and reset after perturbation. Injection
size tests sensitivity, not a proposed tolerance. No training or change to the live controller.

### Source-aligned temporal residual

Use 8-bit limited-range SDR luma, area-resized to half delivered dimensions, for correspondence
only. Match nonoverlapping 12×12 blocks by minimum mean squared code error within ±6 half-size
pixels, excluding incomplete blocks and the search border. Require source block SD ≥3 codes,
best MSE ≤16, second-best minus best ≥4, non-boundary displacement and exact reverse match with
the same screens. These are estimator settings, not acceptable output damage. Reject ambiguous
or inconsistent matches; do not call all rejections occlusions. On the byte-verified chart,
require nonempty support and exact accepted displacement on every static/translation pair.
Apply unchanged to the F1 source only if that check passes. Exclude initial/cut transitions;
report fraction of full image supported, same-support aligned and unaligned RMS residual steps
in full-resolution linear Y, including the preselected 109.526 s event. Sparse or zero support
cannot certify the rest of a frame, and matched motion on a film has no ground-truth label.

Independent source-only stress: on the unchanged matcher grid use seeded 320×180 luma pairs
with dark, mid and bright textured bands. Test integer displacement, a newly appearing unrelated
opaque patch, additive brightness changes (+3 and +12 codes), fractional displacement and a
combined condition. Ground truth comes from generation, not the match. Exclude a block touching
the opaque patch from valid full-block correspondences; count its acceptance as a false match.
Report endpoint error in matcher pixels and nearest-grid accuracy separately (nearest-grid is not
exact subpixel motion). Report visible block coverage and bright-band coverage separately from
precision; an empty accepted set has undefined precision. Do not adapt settings to the results.

### Independent temporal detection: decision protocol, not an executed study

Question: at fixed source, intent, shot state and H, can a viewer distinguish a delivered
endpoint perturbation during motion from the immediate-response reference? This is a detection
task, not a preference vote, training target or substitute for the exact static/replay gates.
The earlier [visibility model](loupe-visibility-cvvdp.md#setup) used an assumed display and
distance. It supplies neither observations on this task nor a verified viewing configuration.

Before presenting media:

1. Reserve separate calibration-only title families for pilot and confirmation, with no overlap
   with F1 or future model test titles. Register windows from the SDR source, including bright
   moving detail, low texture, occlusion and illumination change. Do not discard a clip because
   the block matcher rejects it. Record both match coverage and unsupported area.
2. Pair each clean clip with the same clip rendered at fixed external intent and with a known
   internal temporal perturbation. Register amplitude, waveform, duration in seconds and phase
   against PTS. Use the same prehistory; verify actual delivered modulation, timestamps, lossless
   identity, caps and signalling. Keep byte-identical deliveries as nulls, not positive examples.
3. Verify actual PQ playback, black/peak luminance, cadence, dropped frames, viewing distance
   and surround on the display to be used. Record adaptation and exposure durations. A modelled
   display, HDR tags, or a terminal screenshot cannot verify these. Invalid playback voids the
   trial; do not repair a result by changing playback conditions after unmasking.
4. Present a labelled clean reference followed by two masked intervals in balanced random order;
   exactly one test interval is perturbed on signal trials. Ask which interval differed, not which
   was better. Add a separate “no difference detected” response for null checks (on signal trials
   count that response as nondetection and report it separately; do not assume a 50% chance rate
   for this three-response design). Include independently selected strong controls. Seal the key
   and design before confirmation. No reuse of historical ablation clips, keys or judgments.
5. Use pilot data only to select the dose range and plan observer/title counts. Before confirmation,
   fix the maximum acceptable detection probability, control sensitivity and null false-alarm
   criteria, uncertainty level, handling of repeated judgments, missing trials and stopping rule.
   Account for clustering by viewer and title; frames and repeated intervals are not independent
   observations. Report correct, wrong and nondetection counts per dose/stratum. If controls fail,
   coverage is insufficient or the upper detection bound is not below the approved margin, no
   allowance is established. Failure to find significance is not evidence of equivalence.

Decision boundary: a successful study can support a margin only for its tested displays, motion
conditions and delivered dose range. A detected difference is not automatically objectionable;
accepting a quality/cost trade still needs a separate decision. Without verified playback and
independent observations leave natural-motion jitter unqualified; do not choose a margin from
the F1 lag, the synthetic injection, or the partial-support RMS. No viewing or ratings are
authorized by this protocol alone.

#### Temporal detection title reservation

| Stage | Calibration-only title families | Source identity record |
|---|---|---|
| Pilot | *Hexed*; *A Minecraft Movie* | `phase2/bright-720/manifest.json` (Hexed); `phase2/manifest.json` (Minecraft) |
| Confirmation | *Project Hail Mary*; *The Fantastic Four: First Steps* (2025) | `phase2/bright-720/manifest.json` (trailer 3); `phase2/ff-first-steps-window/manifest.json` (original feature, not excerpt) |

Reserve the entire family, including related trailers and alternate encodes, for its listed stage.
All four were already calibration-only. F1 is diagnostic only and is in neither stage. This is not
the model train/validation/test split. These titles are disjoint between stages, **not** unseen
titles for the project: do not reuse previously examined HDR windows as independent confirmation.
Exclude at least 44.667–54.625 s of the named Project Hail Mary trailer and 1798.000–1801.042 s
of the original Fantastic Four feature, including overlapping footage and any temporal context
needed for a stimulus. Before generation, register nonoverlapping window/PTS and preroll receipts
from SDR only and check for duplicated footage. Two confirmation families alone do not establish
a population-wide tolerance. If pilot precision requires more, register additional calibration-only
families before opening confirmation data.

Readiness: family assignment complete; viewing setup unverified. No measured display response,
physical viewing geometry, playback cadence or independent temporal detection judgments are
established by the source manifests. Do not create or present confirmation trials before the
pilot, playback preflight and prospective decision rule are in place.

Read-only workstation preflight: Windows reported one active monitor label, `Q27G40XMN`.
No present device matched the queried common colorimeter/spectrophotometer names, and `spotread`,
`dispcal`, `dispread` and `DisplayCAL` were not on PATH. This is a discovery result, not proof
that no meter or prior calibration exists. No playback was started or display setting changed.
Physical PQ response, black/peak luminance, viewing distance and actual playback cadence remain
unverified. Track the physical preflight as blocked, not as a failed display or a passed study.

Pilot cores now registered from retained SDR observations only: 48 frames each, Hexed
119.202–121.163 s and Minecraft 9.885–11.845 s (first/last presentation time). Selection
maximized mean absolute adjacent source fifth-moment change on eligible cores, with earliest
tie, no marked cut/flash inside and at least 12 preceding frames since a cut. This ranks source
variation, not perceived jitter. `phase2/temporal-pilot-window-registration.json` pins input,
analysis and flag hashes, all shown timestamps, preceding cut and actual replay origin. Replay
from the registered origin, not the first shown frame. No confirmation media were generated.

Viewing-chain check: DxDiag identified the Q27G40XMN at 2560×1440, 144 Hz, HDR supported,
but the active desktop colour space was `DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709` (SDR).
This does not establish what an exclusive HDR playback session would output. Two installed
Windows HDR calibration profiles contained MHC2 min/peak pairs of 0.030/1180 and 0.410/1120
cd/m²; neither identified the monitor in its device-description tag or supplied characterization
target data. An installed RTINGS profile identified the monitor model, not a measured response
of this particular unit in its playback mode. None establishes the active PQ signal, physical
black/peak or tracking curve. Refresh mode alone does not measure presentation cadence.
Do not present the pilot under the observed SDR state or infer a jitter tolerance from profiles.
Next: verify the intended player's HDR output during a neutral preflight clip, measure display
response/geometry and check actual presentation timestamps/drops before collecting judgments.

Neutral playback preflight: the generated 192-frame 1920×1080/24 Main10 limited BT.2020-NCL/PQ
clip contains six static neutral patches (nominal 2–203 nits). With no renderer or colour override,
`C:/mpv/mpv.com` reported `gpu-next`, decoded transfer `pq`, but target `gamma2.2` / `bt.709`
throughout the sampled eight-second run. Reported refresh was 144.001 Hz, display-sync inactive,
zero reported decoder/VO drops or delayed frames. Swapchain and mistimed-frame telemetry were
unavailable; these counters do not measure physical cadence or screen luminance. The tested
player path targets SDR. Do not run the observer pilot on it. No user configuration or Windows
HDR setting was changed. Evidence: `phase2/neutral-pq-preflight-1/{neutral.mkv,timeline.json,playback.log}`.

Per-invocation D3D11 HDR preflight, same neutral clip: with `--target-colorspace-hint=yes`,
`--target-trc=pq` and `--target-prim=bt.2020`, mpv reported **PQ / BT.2020 as its render target**.
The D3D11 backend nevertheless queried an 8-bit SDR output and logged a successfully configured
`R8G8B8A8_UNORM` / `RGB_FULL_G22_NONE_P709` swapchain. The render target did not prove HDR
presentation; the tags alone do not establish the tone-mapping operation. The VO drop counter
reached 9 within the first 3 s and stayed at 9 through the last 7 s sample. `display-sync-active`
remained `no`; decoder drops and delayed frames stayed at zero. The flat counter after startup
is not a physical cadence measurement. Do not use this run for PQ detection judgments or as proof
that the monitor cannot present HDR. No
persistent settings changed. Evidence: `phase2/neutral-pq-preflight-1/playback-hdr-hint.log`.
Next: with the display in its intended Windows HDR mode, repeat the neutral preflight and check
the configured swapchain as well as the render target. Verify cadence and physical PQ response
in that mode before unmasking or presenting any study material.

After Windows HDR was enabled, the same neutral clip and D3D11 arguments successfully configured
`RGB_FULL_G2084_NONE_P2020` (PQ/BT.2020). Auto format was still `R8G8B8A8_UNORM`; one VO drop
was reported at startup. A second invocation with `--d3d11-output-format=rgb10_a2` and
`--video-sync=display-resample` selected `R10G10B10A2_UNORM` and configured the same PQ colour
space. Display sync engaged at 6 refreshes per 24 Hz frame; sampled counters ended at 0 decoder
drops, 0 VO drops, 0 mistimed and 16 delayed frames. DXGI still described DISPLAY1 as 8 bits:
the 10-bit swapchain is not proof of link/panel precision. The software HDR colour-space check
passes; physical cadence and PQ tracking remain unverified. No persistent settings changed.
Logs: `neutral-pq-preflight-1/playback-{windows-hdr-on,hdr10-cadence}.log` under `phase2/`.

Cadence instrumentation follow-up: a bundled `PresentMon_x64.exe` was found under NVIDIA
FrameViewSDK (not on PATH). The scoped timed recorder exited with status 1 before mpv started;
the direct recorder diagnostic also exited 1 without an error message. No presentation CSV was
produced. The process token was not elevated and did report Performance Log Users membership;
the exit code alone does not establish a permissions cause. No elevation, system-wide trace,
observer playback or configuration change was performed. Retain the verified PQ swapchain result;
do not infer scanout cadence or physical luminance from mpv's counters.

### Offline temporal pilot assets (not observer judgments)

Use both registered 48-frame pilot cores. Replay all plan rows from the registered origin;
emit only the registered PTS. Fix external intent at full requested expansion, chroma 1.25,
PTW on/0.25, H1000, both protections on; fixed normalized detail 1. Clean normalized endpoint
is 0.4. For pilot signal clips only, add `d*sin(2*pi*2*(t-0.5))` during `0.5 <= t < 1.5`
seconds from first shown PTS; d = 0.01, 0.03, 0.09. Prehistory and all other frames retain 0.4.
These are diagnostic input doses, not approved losses or thresholds. A null is an exact file
copy of the clean interval. Keep generated media internal and unpresented. Check emitted PTS,
native packed identity, tags, decoded caps, clean-versus-signal differences and out-of-pulse
residuals before masking. Preserve no-ops and anomalies; do not select different windows or
increase doses after seeing their results. Do not open the confirmation set.

Result: all eight rendered clips passed the pre-masking checks (48 registered PTS, packed-sample identity,
tags, decoded H1000 caps). Peak decoded RGB/Y: Hexed 968.019/858.391 nits, Minecraft
620.178/600.597. Largest frame RMS Y difference from the clean clip inside the pulse, d = 0.01,
0.03, 0.09: Hexed 0.994, 2.775, 8.221 nits; Minecraft 1.135, 3.147, 9.337. Outside the pulse it
stayed at or below 0.019 nits. Each null is a byte copy of its clean clip. Nothing was viewed and
no confirmation title was opened. The first run hit the 900 s limit during Minecraft d00
verification under the 10% CPU cap; its partial outputs were deleted and the resumed run used
`--benchmark` (same memory and time limits). Evidence: `phase2/offline-pilot-1/{hexed,minecraft_full}/`
`verified.json` and `d??.json`, `run.log`, `run-2.log`.

Ready for masking. Remaining before any observer session: physical cadence and PQ response on
the display, then the masked pilot itself. Both are deferred by the user.
