# RC-v1 quality-first objective and preservation contract — proposal

Status: **structure approved; numerical limits unresolved**. After selecting quality/preservation
first, the user approved this structure and one compact measurement panel: metric fixes/validation,
retained evidence first and only missing aligned stage captures on declared calibration cases.
No broad N/J grid, held-out tuning, teacher labels or training. [GOAL](../GOAL.md) remains authoritative.

## 1. Recommendation

Keep the approved v4 intent target, but treat faithful intent and preservation as **joint admission
requirements**. Among admissible controls, require a demonstrated reduction in conversion damage
without a regression in protected structure, colour or temporal behaviour. Do not optimize a weighted
"better HDR" score, maximize sharpness, or reward a tiny reduction in expansion MAE by itself.

The intended benefit is **less added distortion at the requested HDR rendering**, not merely a closer
approximation to a deterministic formula. Known synthetic signal properties can establish distortion;
converter output is never ideal-HDR ground truth. Natural-source quality claims require validated
measurements and a separately approved preservation contract.

Reject the learned-controller case if a fixed/simple analytic rule supplies the same useful behaviour.
This is not a proposal to abandon the model goal; it prevents training an unnecessary model to satisfy
that goal's wording. No new maps, tone mapper, exposure knob or expanded learned authority is proposed.

## 2. Authority and target stay unchanged

- D>J>V, deband floor4, JD4 local cap3.5, existing skin/face policy and qualified native state lifecycle.
- Bounded scalar operating controls: N in203–1500nits and J in1–1.6; no spatial rendering maps.
- Original-source mean-light budget B=1.6*203*mean(y0), enforced outside learned authority.
- Chroma request, PTW enable/strength, shadow and sky switches remain direct native controls.
- Requested H remains external model context and a hard output constraint, not a target to attain.
- At amount zero, native N203/J1 overrides remain; zero is not a colour-processing bypass.
- The fixed reference recipe remains N1500/J1.6/H1000 with the complete pinned settings in GOAL.

Let yR be the reference post-D/J luminance **before PTW**, and AR its actual native budget-resolved
amplitude. The prescribed expansion remains:

    E_request(p) = u * ER(p) = u * AR * yR(p)^5

For the candidate, record post-D/J y and actual amplitude A separately:

    expansion_error(p) = A*y(p)^5 - E_request(p)
    base_drift(p)      = 203*(y(p)-y0(p))

Do not allow base drift and expansion error to cancel in one signed mean. Logged formation moments
are post-PTW and do not reconstruct the prescribed post-J spatial field. PTW preserves Y algebraically,
not bit-for-bit; stage-specific numerical residuals remain visible.

Requested H can change J upstream. Final clipping or guard contact nevertheless does **not** by itself
explain pre-ceiling expansion error. Keep the original target when reporting constraints; do not
replace it with a more attainable candidate or a reference recomputed at requested H.

Source support is fixed independently of the evaluated candidate. Zero-support expansion has zero
absolute target and undefined relative achievement. Masks/support counts must not disappear because
a candidate darkens, neutralizes or clips their pixels.

## 3. Proposed admission and comparison order

| Level | Proposed requirement | Current status |
|---|---|---|
| Hard validity/authority | Valid declared source, timestamps/state/package identity; bounded controls; direct settings unchanged; finite/nonnegative output; explicit budget; float and actual named-decoder channel/Y<=H | Existing implementation checks and stated calibration coverage; not universal domain qualification |
| Intent fidelity | Separately bounded shortfall/overshoot, spatial error/tails and base drift; full-chain zero checked without bypassing colour processing | Target and measurements exist; numerical admission limits unresolved |
| Absolute preservation | Acceptable total delivered highlight/colour/detail loss, not just a difference from an equally damaged comparator | Not qualified; loss budgets unresolved |
| Incremental preservation/temporal | No material regression against each applicable frozen analytic comparator, with independent metrics and source-fixed support | Metrics need the repairs/validation below; noninferiority margins unresolved |
| Useful quality | Resolved improvement in at least one approved distortion/preservation quantity, while all other gates hold | Not demonstrated by local N/J sensitivity |
| Resource acceptance | Actual feature/state/inference and delivery costs within reviewed budgets; quality improvement must justify extra cost | Baseline characterization exists; model acceptance budgets unresolved |

All admission limits are componentwise: one good average cannot compensate for a failed cap, lost
highlight patch or excessive temporal residual. No missing limit is implicitly zero, infinite or
"whatever the present run achieved". Exact replay/identity checks and hard caps are distinct from
quality limits. The existing mean0.1/max1 PQ-code reconstruction-model gate is not a visibility,
model-fidelity or preservation tolerance.

Once intent tracking lies within a justified admissible band, further tiny field-MAE improvement is
not the primary objective. Within that band, compare a vector of validated preservation quantities.
Retain nondominated conflicting results as ambiguous; do not invent weights to force a winner.
The allowable band, practical minimum quality improvement and aggregation rules require review.

## 4. Comparators that learning must beat

1. Reference-moment endpoint policy: N=203+u*AR, J1.6.
2. Source-moment endpoint policy: N=203+u*A_source, J1.6, where
   A_source=min(1297,0.6*203*m1_source/m5_source), with zero expansion support at m5=0.
3. A reviewed fixed/simple-J analytic comparator, to distinguish a constant correction from scene
   awareness. J1.56 is the common inward-boundary minimum of the completed local grids, **not** a
   selected optimum or default. No further comparator render or parameter selection occurs now.

Comparisons use identical source windows, requested settings, state initialization rules, renderer
and delivery profile. Each operating policy evolves its own actual post-J renderer state; do not
force equal white pixels when different J legitimately changes them. Do not choose the easiest
comparator after seeing each result. Freeze applicability and comparison rules before held-out work.
Fixed v4 remains the full-request reference; it is not an intent-matched lower-amount policy merely
because a diagnostic amount field was changed.

Reuse genuinely shared reference/source work. The current analysis pass already renders the reference
configuration; a second full reference encode is not unavoidable analytic controller cost. A future
source-only analysis path could remove reference-J work, but no such saving is measured yet.

The present evidence does not justify learned usefulness: face/Minecraft analytic equality occurs on
endpoint-limited windows, the budget-limited pattern differs, and every local mean-error minimum is
the same tested J1.56 point. A model must earn **scene-dependent** benefit against the simple comparator,
not just imitate this observed correction. Unused predictor fields/heads require an explicit versioned
contract revision; all approved external controls and native temporal state remain intact.

## 5. Preservation measurements and present gaps

| Quantity | Required comparison/support | Existing limitation and proposed remedy |
|---|---|---|
| Expansion and base mapping | Pre-PTW post-J field versus fixed uER; source203 mapping and intent-matched baseline reported separately | Current field MAE/max samples every sixth frame; signed regional means can cancel damage. Add signed shortfall/overshoot, absolute/local tails and complete coverage for any hard temporal claim |
| Highlight structure | Source/reference-fixed highlight patches, edge profiles and known textures at native and delivered stages | p99, bright area and global detail gain do not measure local flattening. Measure local contrast/texture transfer and worst-patch loss; do not demand that a dark shot reach H |
| Genuine detail versus noise/grain | Known clean texture paired with controlled contamination; source-fixed natural support used only within validated limits | Existing high-pass gain counts strong grain as detail and misses orthogonal error; flat RMS is not isolated added noise. Separate structural fidelity, corruption energy and excess noise. Do not reward maximum gain or minimum energy |
| Chroma/hue | Source chromatic support; expected selected-control behaviour and matched baseline; intentional PTW pull separated | Current ratio is a ratio of mean radii; hue p95 omits lost support; "neutralized_fraction" includes darkening. Separate darkened/neutralized pixels and local/tail loss; near-neutral/black hue stays undefined |
| Delivery damage | Aligned pre-guard, post-guard and decoded images under one pinned pack/codec/decoder, with shared source support | Lossless P010 identity is not lossless RGB. Existing two-decoded-stream comparisons isolate incremental guard damage, not shared absolute420 loss |
| Static temporal behaviour | Candidate-minus-comparator delivered residual at identical source/PTS/initial state, scored locally | ROI means hide spatial cancellation; the unsmoothed comparator's self-residual is zero by construction. Use pixel/local residual distributions plus event and nonevent records |
| Moving temporal behaviour | Residual transported by source-derived correspondences with visibility masks and actual dt | Current successive differences are uncompensated. Validate on known motion before using natural motion; report occlusions/uncertainty and never warp across a cut |

Recommended conservative signal policy: protect known clean texture and intentional structure; use
only known injected contamination to validate a noise-removal objective. Do not classify natural
source grain as expendable from the current high-pass cutoff. A broader natural grain-removal goal
would be a separate decision, not an inference from the archived roadmap.

For delivery attribution, let F be pre-guard native RGB, G(F) guarded RGB, and T the pinned
packing/quantization/lossless-codec/explicit-left reconstruction. Keep:

    guard change             = G(F) - F
    unguarded420 alteration   = T(F) - F
    delivered guard change   = T(G(F)) - T(F)
    total delivered alteration = T(G(F)) - F

The unguarded decode is an attribution control, not an acceptable output if it exceeds H. The last
two terms above distinguish incremental guard damage from damage shared by both delivered streams.
Pre-pack RGB-ray preservation does not guarantee decoded hue or local-contrast preservation.

Whole-title mean guard loss was0.399% of total luminance, while one frame lost13.57% of its mean.
Neither number is an accepted loss budget. Preserve absolute and local loss evidence even if a new
controller is noninferior to the baseline. Scalar N/J may not be able to fix delivery damage; if no
acceptable operating point exists, revisit the delivery/supported-domain decision explicitly rather
than lower the requested amount, waive H, desaturate globally or expand model authority silently.

## 6. Temporal and control-response rules

Use the measured **no-additional-amplitude-filter** path as the proposed comparator, not a guarantee
of acceptable learned jitter. Keep immediate hard-budget/cap reductions, native flash/cut precedence,
existing white/face state rules and exact reset/preroll reconstruction. No hidden smoothing fallback.

For delivered luminance, assess candidate-minus-baseline residual r_t and changes in that residual;
report the mathematical-target error separately. On static content, evaluate local/pixel residuals.
On moving content, compare r_t to the source-motion-warped previous residual on known-visible support.
Use actual rational timestamps for rates; no fixed2%-per-frame law or assumed cross-cadence identity.
Numerical temporal admission limits remain unresolved. All events stay in the report, not just the
nonevent maximum. A source change is not automatically controller flicker.

Later interaction evidence should be paired by mechanism, not a new Cartesian render grid:

- Amount: zero/intermediate/full with endpoint-limited, budget-limited and zero-support content.
- Chroma1/1.25/1.5: chromatic and neutral controls; do not demand an output saturation multiplier.
- PTW Off/On0/On.25, plus On1 boundary: eligible tint and ineligible controls. Off bypasses pull/handoff;
  On0 retains handoff. Selected strength remains independent of chroma; pixels need not be invariant
  when N/J changes the tone target. Intentional pull is not an automatic colour-preservation failure.
- Shadow On/Off at chroma1.5 on dark chromatic support; chroma1.25 retains its legitimate no-op.
- Sky/pastel On/Off on qualifying pale colours and controls; never disables PTW's internal exclusions.
- Binding and loose H, saturated edges and textured highlights; preserve endpoint/H independence.
- Keep skin/face policy fixed. Cross controls only where eligibility or a binding constraint changes.

## 7. Explicit assessment outcomes

- **Feasible:** all reviewed admission gates pass. Compliance alone is not useful learning.
- **Constraint-limited:** stage-specific evidence proves a relevant binding limitation; retain the
  original request, actual achievement and cause. A final cap contact alone is insufficient.
- **Tested-envelope unresolved:** no tested control meets the criteria. A finite grid is not a proof
  of global infeasibility and produces no fabricated compliant label.
- **Ambiguous:** metric conflicts, missing tolerances/support or insufficient numerical separation
  prevent a justified choice. Retain the alternatives; no unique ideal target follows.
- **Invalid:** source/state/package/authority/hard-output contract fails. Reject without a silent
  constant-controller replacement.
- **Preservation-infeasible:** supported controls cannot satisfy the justified absolute/incremental
  preservation contract. A cap pass does not rescue qualification.

Any later assessment record must bind source/settings/state/renderer/delivery/metric identities,
controls, measurement stages/support counts, metric vector, active constraint evidence and outcome.
Teacher algorithm, selection/tie-breaks and training targets remain a separate later proposal.

## 8. Minimal later evidence, only after review

1. Validate the proposed measurements on a compact constructed panel: clean texture versus known
   contamination, flat patches, neutralization versus darkening, near-white/pale colours, saturated
   textured highlights, static holds and known translation with cut/flash/unequal timestamps.
2. Reuse retained calibration evidence first. Predeclare a typical case, endpoint/budget-limited
   cases and the known worst-loss frame with neighbours. Identify missing stage arrays explicitly;
   reacquire only necessary stage evidence, never infer absolute420 loss from aggregate logs.
3. Compare the matched analytic policies and reviewed fixed/simple-J challenger with aligned stages,
   complete declared-frame coverage, source-fixed supports and separate absolute/incremental gates.
4. Review numerical uncertainty, metric validity and proposed acceptance values before any candidate
   selection or teacher generation. Calibration establishes measurement behaviour, not an automatic
   acceptable-HDR threshold. Preserve an untouched title-separated qualification population.

The user subsequently authorized this bounded measurement panel, not the unresolved quality limits.
It does not approve known13.57% frame-mean loss, a one-code visibility rule, an error bound equal to
an observed maximum, or the archived5% overhead budget. Absolute preservation, intent/noninferiority/
temporal limits, worthwhile quality gain and resource budgets remain explicit review items.

## Review requested

Approve or revise these directions before implementation:

1. Intent fidelity and absolute/incremental preservation are simultaneous gates; once faithful,
   prioritize validated preservation rather than ever-smaller expansion MAE.
2. Protect known signal, use no preference labels, and leave unvalidated natural detail/noise/halo/
   banding judgments diagnostic. Use mechanism-targeted metric validation, not another broad grid.
3. Require a scene-dependent quality gain over both analytic policies and a fixed/simple-J challenger;
   if they tie or win, report no useful learned authority instead of manufacturing a model objective.
4. If mandatory delivery cannot preserve acceptable structure, revise that supported profile through
   an explicit decision rather than ask N/J to conceal the loss.

The structure and bounded panel are approved. Numerical tolerances, teacher selection, Gate2,
human HDR readiness, shipping, production defaults and application integration are not. Review
the measured panel and proposed numerical limits before further supervision or training.

## Teacher options after Candidate 01 — proposal, 2026-11-25

Candidate 01 tested the simplest teacher: native feasible amplitude at fixed N1500/J1.6. The
source-analytic law tracks that teacher to a mean of 0.07–1.56 nits of amplitude per title, and the
fitted model lost to the law on the held-out title. Under item 3 above, that is no useful learned
authority. Ways forward:

| Option | Teacher | What a model could learn | Needs first |
|---|---|---|---|
| A | None: the source-analytic policy is the RC-v1 controller | Nothing; no SD-net | Phase 5 qualification of the analytic controller |
| B | Largest amplitude per window that meets the absolute and incremental preservation limits; bounded native search over N, J fixed | Where guard and delivery damage binds. At fixed N, whole-title mean guard loss was 0.399% but one frame lost 13.57% | Approved numerical preservation limits (Gate 2) and a search budget of about five renders per window |
| C | Wider authority, such as regional controls | Spatially varying expansion | Explicit contract revision and new native authority |

Recommendation: B. It is the only option with measured content dependence inside the approved
controls. A window where no tested N meets the limits is "tested-envelope unresolved" (section 7),
not a fabricated label. Whether the constrained optimum itself varies with content is unmeasured;
the first B evidence should test that on calibration titles before any target generation.

Selected: B with the calibration pilot (user, 2026-11-25). The optimum varies by content, but at a
1-code limit it equals the largest level without ceiling contact on all 30 sampled frames; see
[the pilot](rc-v1-calibration-results.md#option-b-teacher-pilot-calibration-only). The user approved
the 1-code limit. On unseen windows the contact rule failed it, and the guard rule (largest endpoint
without delivery-guard action) met it on all 64 samples; see
[the evaluation](rc-v1-calibration-results.md#exact-endpoint-rules-on-unseen-windows).

Outcome rules for the guard rule: bisect each frame's endpoint from the policy request, with seven
reference-delivery probes to 1/32 of the request and up to six 1/64 repair steps if state coupling
brings guard action back. Feasible: the request needs no reduction. Limited: lowered to the largest
tested guard-free endpoint. Unresolved: no convergence within 13 probes, a hard failure with no
label. Invalid: delivery verification fails. The search is deterministic for a fixed renderer,
plan and timeline.

## Evidence references

- [Active goal and phase1 contract](../GOAL.md).
- [Native stage/state/plan contract](../state-aware-execution/rc-v1-native-contract.md#tensor-and-plan-interfaces).
- [Calibration results and limitations](rc-v1-calibration-results.md#native-source-onlyreference-moment-discriminator).
- [Delivery contract and measured guard costs](rc-v1-encoded-ceiling-design.md#approved-reference-delivery-direction--2026-11-17).
- `tools/state_aware/rc_calibrate.py:142–175`: existing colour/detail measurements; `:178–213`: sampled field/drift measurements.
- `tools/state_aware/rc_analytic_compare.py:13–33`: delivered differences, explicitly not motion-compensated.
- `tools/state_aware/rc_temporal_joint.py`: controlled temporal/preroll evidence, not natural-motion qualification.
