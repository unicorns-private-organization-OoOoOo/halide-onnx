# Brightness2: prospective full-film usability validation

## Status and authority

**Design complete; six new SDR films required. Not ready for review.** The user authorized protocol preparation and explicitly chose **fresh full-film titles**, not trailers and not new windows from already exposed films. This document defines the complete design and preparation requirements. It does not authorize or claim completed ingestion, fitting, rendering, stimulus preparation, ratings or deployment.

The normative machine-readable design is [brightness2-validation-protocol.json](brightness2-validation-protocol.json), SHA-256 `a951ff5b7ce0b61b5bf04add3e1bcb105e61f89e101384a017e78ab487db50af`. It pins current inventories, old measurements/results and relevant source implementations. Exact new source identities, selected windows and predictions require later separate binding manifests; they are not invented here.

Three locks are distinct:

1. **Design lock, now:** exclusions, sampling/reserve rules, primary and comparator procedures, old training labels, review task, metrics and decision rules.
2. **Cohort lock, after eligible films and preparation authorization:** source identities/exposure aliases, complete eligible-shot lists, six selected title groups, twelve windows and ordered reserves.
3. **Prediction lock, before any review:** final model parameters, exact delivered stimuli/features, neutral manifest and every procedure's logits/probabilities.

## Question and primary procedure

Does **bounded full-shot mean usability prediction** improve prospective usability log-loss over the old-data constant on new full-film title groups, without relying on which fresh candidates the reviewer leaves uncertain?

Primary: `bounded_dense_mean`. It uses all 144 frames, the frozen 17 features' valid means and availability fractions, training-only median/standard-deviation preprocessing, and `3*tanh(z/3)` on retained columns. This primary is selected before fresh labels. It avoids the known sparse temporal blind spot; choosing it follows adaptive development on old data, not an independent old-data winner test.

Diagnostic comparators, all reported without replacing the primary after results:

- `bounded_sparse_mean`: the same availability-aware summaries at frames 0, 48 and 96; explicitly a sparse-coverage comparator, not a shipping recommendation.
- `bounded_dense_extrema`: valid mean/minimum/maximum/fraction over all frames.
- `unbounded_dense_mean`: the prior full-shot mean procedure without tanh.
- `old_training_prevalence_constant`: one hierarchical prevalence estimated only from old definite labels.

No preference model is fitted or evaluated in this study. No source-reference judgment or A/B preference pass is required from the reviewer.

The supplied film pool is a convenience sample, not a representative draw from all films. Six title clusters are the evidence units; 48 related candidate judgments do not create 48 independent observations. There is one reviewer and no repeatability measurement. Even a GO result is a limited research-advancement signal, not statistical significance, calibrated safety or deployment permission.

## Source prerequisite and exposure boundary

The current full-film inventory contains **42 files in 25 canonical groups**. Every group appears in the union of known prior human-review/calibration groups. No current full-film group qualifies.

The user must supply accessible paths to **six additional SDR feature films** before stimulus preparation. Additional eligible films may form ordered technical reserves; they do not increase the twelve-shot or 48-judgment budget. Another encode of an exposed film, a sequel/franchise connection, a trailer, or a new interval from an old film is not a fresh title for this protocol. No purchase, download or conversion is authorized by this plan.

The JSON contains a conservative **51-group exclusion union** covering every existing film and trailer inventory group plus the frozen Loupe/brightness1 human-label ledgers. This deliberately excludes prior project analysis and unlabeled training exposure as well as direct ratings. It avoids claiming that a trailer with no human label is wholly untouched.

For every supplied film:

- Record release title/year and a verified franchise/family alias, canonical group, source path and immutable file identity. Use the pinned existing title-group function plus an explicit alias ledger; an unfamiliar filename does not establish novelty.
- Reject a group/family matching the exclusion ledger or another selected film. Resolve uncertain identity or documented exposure before eligibility; **unknown exposure is not evidence of absence**.
- Record the available project's human-label, tuning/analysis and learned-context exposure evidence separately. No claim is made about generic detector pretraining or undocumented history outside the available records. No learned scene encoder participates in this validation.
- Verify a complete SDR BT.709 source, native constant frame rate `24000/1001` or `24/1`, width at least 1920, and sufficient content/shot metadata. PQ/HLG, variable-frame-rate inputs, and newly tone-mapped HDR-to-SDR conversions are outside this fixed study.

Freeze the supplied pool before sampling. If multiple copies represent one new title, select greatest native resolution, then greatest bit depth, then lexical canonical path, before model outputs exist; retain the chosen file digest. All availability, exclusions and technical ineligibility reasons remain auditable.

## Deterministic twelve-window sampling

Use the existing full-film cut/crop inventory approach, not trailer heuristics. Source-only ingestion and technical QC occur only after preparation is authorized. No candidate output, model score, expected usability or preferred appearance enters the eligible pool.

An eligible source segment:

- lies at least 300 seconds after the declared content start and 600 seconds before content end;
- lasts at least 6.5 seconds;
- supports a complete 144-frame window inside one cut segment with 0.25-second cut margins;
- has valid source-only letterbox crop and technical decode/colour metadata.

Start at the first decoded frame at or after `round(segment_start + 0.25, 3)` seconds. Record actual presentation timestamps. Keep **144 frames**, not an assumed rounded six-second duration: that is 6.006 seconds at 24000/1001 and six seconds at 24 fps. The selected starts in one title must be at least 600 seconds apart.

Freeze seed **202611092**. Rank by SHA-256 of UTF-8 compact JSON `[seed, domain, identity]`, ascending digest with serialized identity bytes breaking an exact digest tie. Serialization is `ensure_ascii=False`, `separators=(',', ':')`, no whitespace/newline, and arrays/scalars only. The seed is an integer; segment times are fixed three-decimal strings. Literal domains are `titles`, `segments`, `review-shots`, `candidate-labels` and `initial-candidate`.

- Title identity is the canonical group. Select the first six eligible distinct franchise families by title rank; retain all remaining titles as reserves.
- Shot identity is `[canonical_group, source_sha256, segment_start_string, segment_end_string]`.
- Rank all eligible segments within a title. Select the lexicographically first pair of rank positions with distinct segments and start separation at least 600 seconds. Searching valid pairs avoids a greedy first shot making a feasible title appear impossible.
- A title with no valid pair is technically ineligible. Freeze the complete eligible lists, rank keys, selected pair and ordered alternatives, not merely the seed.

Presentation order uses the selected segment identity under `review-shots`; assign public IDs v01–v12 in that order. Each deduplicated candidate identity is `[selected_segment_identity, delivered_full_sequence_sha256, timing_sha256, presentation_metadata_sha256]`. Rank those identities under `candidate-labels` and assign c01–cK within the shot. The minimum `initial-candidate` rank of the same identities determines the initially displayed candidate. Retain all realized mappings privately; no dependence on model scores or labels.

### Technical replacement rules

Before review, a source/window may be replaced only for unavailable/changed source bytes, decode corruption, unsupported SDR/rate/geometry, insufficient complete frames or cut crossing, invalid crop, or failed delivered HDR10/timing/encoding verification. Take the next valid pair/title in the frozen rank order; retain the failed identity, evidence, reason and replacement mapping. Complete all replacements and reseal the final panel before exposing it for review.

Low brightness, an unattractive real conversion, model disagreement, identical alternatives, an uninteresting title card, or an unfavorable/uncertain verdict are **not** replacement reasons. No manual beauty selection is permitted.

Once any panel candidate receives human review, do not substitute new content or expand the budget. Resume or repair playback of the identical verified stimulus where possible. A genuinely unresolved technical failure leaves the original evidence intact and makes the primary panel technically inconclusive.

## Four fixed alternatives per shot

| Cell | Budget factor | AMP_MAX |
| --- | ---: | ---: |
| b0a0 | 1.1 | 700 |
| b0a1 | 1.1 | 1500 |
| b1a0 | 1.6 | 700 |
| b1a1 | 1.6 | 1500 |

Keep the brightness1 pipeline: `D>J>V`, gain 1.6, deband floor 4, E_MULT 1, LOOK 1.25, `ptw,taper,sky`, WHITE=shot with a fresh reset for every cell. Reference white remains 203 nits and the native linear channel ceiling 1000 nits. AMP_MAX 1500 is a nominal endpoint, not permission to exceed that ceiling. Output width is 1920; preserve the source crop/aspect ratio.

Decode the exact source window once and reuse it for all four cells. Pin source-frame bytes, actual frame/timing identity, native executable and tools, complete commands, crop and private white logs. This is the existing total pipeline response to controls; do not artificially match downstream white/detail state.

Use the existing verified Main10/PQ/BT.2020/limited-range HDR10 path with mastering/light SEI. All alternatives in a shot receive identical presentation metadata, including light metadata set to the maximum across its four cells. No asymmetric player tone-mapping hint may reveal a condition.

Deduplicate only complete delivered 144-frame decoded 10-bit YUV sequences with identical timing and presentation metadata. Retain all nominal-cell aliases; assign each unique stimulus a neutral ID/file and **one** usability judgment. Near-identical appearance or sampled-frame equality is insufficient. Identical cells remain in the panel as aliases, not a reason to find a more responsive shot.

## Final model fitting and prediction commitment

This occurs only after separate preparation authorization. Existing nested-fold weights and fold-specific constants are not final prospective models.

1. Take only the **33 old definite brightness1 candidate labels** and the pinned old design matrices. The six old uncertain candidates do not enter usability preprocessing/fitting. No fresh source/candidate feature value or label enters fitting.
2. For each declared learned procedure, select lambda `0.1 / 1 / 10` by leave-one-label-bearing-old-title-out CV over the five eligible old titles. Refit medians, imputation, population scaling and retained-column masks inside each training fold. Use the existing equal-title/equal-eligible-shot/equal-observation loss. Select the largest lambda within `1e-12` of the minimum mean validation-title log-loss.
3. Fit each procedure once on all 33 old definite candidates at its selected lambda. Preserve the existing unpenalized intercept, slopes-only ridge penalty and convergence settings. Bounded procedures apply their fixed tanh without subsequent scaling; unbounded dense means do not.
4. Compute the single constant as old-data hierarchical usable prevalence, not raw fresh prevalence or a copied held-out-fold constant.
5. Freeze weights, scalers, selected lambdas, old-data IDs and code/runtime hashes **before measuring fresh candidate features**. Source-only eligibility must not depend on these models' outputs.
6. Measure every delivered frame at analysis width 640 with the frozen feature/availability semantics. Predict every procedure for every unique candidate, including candidates that may later be uncertain. Record raw logits and probabilities.
7. Commit prediction bytes/digests to the exact stimulus/feature/manifest hashes before any human review. Keep predictions, cell mapping, model identities and expected outcomes private. Do not inspect partial verdicts or revise a model after any fresh rating arrives.

## Reviewer task and workload

**Twelve scenes; at most 48 usability judgments; zero A/B preference trials; no hidden repeats.** Exact deduplication may reduce the number of unique judgments, but never silently increases it. One full play of each unique clip is at most about 288 seconds of video; pausing, comparison and deliberation add time, so no session-duration promise is made. Breaks and resume are supported. Repeatability is unmeasured because no repeats are included.

Question: **“Is this candidate acceptable for this shot without requiring correction?”**

- **Usable:** acceptable without requiring correction.
- **Reject:** would want it corrected or would not use it.
- **Uncertain:** viewed, cannot decide usability.
- **Skipped:** no assessment; terminal but unknown.

View one complete clip before a definite verdict. Replay, pause and time-preserving switching among the shot's alternatives are allowed. Give absolute usability, not a forced favorite: multiple, all or none may be usable. Untouched candidates remain unreviewed, never implicitly usable. Optional issues come after the verdict; empty means unreported and Other requires nonblank text. Do not show model-derived suspected defects.

Use a legitimate critic-only session mode. Neutral shot order, candidate labels/order and initial candidate are randomized with domain-separated ranks and frozen in the manifest. No title, parameter, model or prediction information appears in the UI; the image itself may reveal a film, so this is condition/model blinding, not guaranteed source blinding.

Keep existing HDR/display/player/room conditions consistent and record operator-reported conditions without changing them automatically. Save each explicit response and revision append-only against the manifest. Close the whole panel with terminal responses—including uncertain/skipped—before unsealing scores. An interrupted or unreviewed panel is incomplete; no favorable-result early stopping or automatic re-review is permitted.

## Analysis and fixed denominators

For definite unique candidates, compute stable raw-logit binary log-loss and Brier score. Primary comparison is **bounded dense means minus the old-training constant** on the same observations. Negative loss delta favors the primary.

Weight titles equally, then eligible shots within a title equally, then definite unique candidates within a shot equally. Empty shots/titles do not contribute zero loss; their metrics are null. Publish all six titles' planned/deduplicated counts, usable/reject/uncertain/skipped/unreviewed counts, shot coverage, losses and paired deltas, plus observation-pooled metrics. Accuracy uses the existing half-credit numerical probability tie rule at `1e-12`.

Uncertain is not target 0.5; skipped is not reject. Definite-only scoring describes the candidates the reviewer could classify, not necessarily the whole planned panel.

### Missing-outcome sensitivity over the fixed panel

Within each title, give each unique candidate in shot s weight `1 / (2 * K_ts)`, where K_ts is that shot's deduplicated count. Keep definite-label contributions fixed. For each unknown verdict, evaluate the primary-minus-constant log-loss difference at y=0 and y=1, and use the minimum/maximum as its lower/upper contribution. Sum to normalized per-title bounds `[l_t, u_t]`. The global fixed-panel bounds `L_LL, U_LL` are the arithmetic mean of the six title bounds, equivalently candidate weight `1 / (6 * 2 * K_ts)`. Apply the identical normalization to Brier bounds.

Use stable logits for these calculations. The bounds are missing-outcome sensitivity intervals, **not confidence intervals, imputed labels or a claim that uncertainty has an objective binary answer**.

### Fixed research-advancement rule

Numerical epsilon is `1e-12`, not a justified practical-effect margin. The rule is an operational research screen, not a powered test or deployment-safety threshold.

- Broken identity, blinding, source/prediction freeze, contaminated fitting, undeclared substitution or unresolved technical failure: **INCONCLUSIVE — invalid protocol/technical panel**.
- Unreviewed/interrupted panel: **incomplete**. Fewer than five titles with any definite verdict: **INCONCLUSIVE — insufficient definite-title coverage**.
- **Observed screen PASS:** definite-only macro log-loss delta < −epsilon, at least four definite title deltas < −epsilon, and paired macro Brier delta ≤ epsilon. Otherwise observed screen MISS.
- **Overall GO:** observed screen passes, fixed-panel `U_LL < −epsilon`, `U_Brier ≤ epsilon`, and at least four title upper log-loss bounds < −epsilon. Unknown verdicts therefore cannot reverse these gates.
- **Overall MISS:** observed screen fails and at least one gate is impossible even with favorable unknown labels: `L_LL ≥ −epsilon`, or `L_Brier > epsilon`, or fewer than four title lower bounds < −epsilon.
- **Overall INCONCLUSIVE:** every other case, including observed success dependent on unknown verdicts.

GO means only “advance to separately authorized further validation.” No secondary procedure may replace a failed primary, and no result permits automatic deployment, threshold selection, fresh-label training or a new search. Report all predeclared comparators even when unfavorable.

### Selection-risk diagnostics

Rank every unique candidate by raw logit, including unknown verdicts. Split top ties within `1e-12` equally. Across twelve shots retain usable mass U, reject mass R, uncertain mass A and skipped/unreviewed mass S, summing to 12. Report `R/12`, unknown top mass `(A+S)/12`, and the sensitivity interval `[R/12, (R+A+S)/12]`. Do not renormalize to `R/(U+R)`. Keep this secondary diagnostic outside the GO gate because no acceptable risk threshold has been established.

## Required later implementation and handoff checks

Existing `render_brightness.py` hard-codes the brightness1 identity/seed; `brightness_review.py` requires that experiment identity and enforces preference completion. The loader permits an empty trial list but documents identity-collapse use. Later preparation must add an explicit fresh critic-only mode while preserving old session contracts—never fake preference completions or claim four distinct cells collapsed to bypass the barrier.

The prior metric helper accounts for usable/reject/uncertain only. A prospective analysis path must explicitly retain skipped/unreviewed mass and implement the fixed-panel bounds above. These changes are requirements of the future preparation phase, not claimed finished code in this protocol-only deliverable.

Before announcing review readiness, verify:

- six qualifying source/family groups and frozen source/alias/exposure/cut/reserve manifests;
- all old-data-only fits and scalers, final model hashes, no fresh features in training;
- actual 144-frame source/candidate alignment, source-window identities, full-frame deduplication, common HDR10 metadata and neutral manifest;
- complete sealed prediction set bound to exact candidate bytes;
- real critic-only UI, full-clip viewing, switching, explicit uncertainty/skip, append-only save/resume and failure handling on isolated fixtures;
- exact displayed review count and a user notification that stimuli are ready.

Future temporary/model/analysis work stays under `cmake-build-director/brightness2-validation/` in this checkout. The neutral review session, when separately authorized, is `G:/state-aware/brightness2/`, with public `manifest.json`, `verification.json`, `media/` and `ratings/critic.jsonl`; `key/` holds the cohort, final models, render aliases, sealed predictions and freeze receipt. Source/media I/O is serial, with verified serial publication from local work. Refuse any existing study destination rather than overwriting or silently reusing it.

None of those later actions starts automatically. **Next prerequisite: six likely eligible new SDR full-film paths.** Provisional intake may check file existence, title/family identity and recorded exposure using existing metadata only. Then seek explicit preparation authorization **before** probing/cut/crop ingestion, source decoding, definitive technical eligibility, cohort binding, fitting or rendering. The user has nothing to rate now; remind them of the up-to-48-judgment usability review when the prepared session is actually ready.

## Authorized preparation record

The six requested films were supplied and the user explicitly approved preparation. The original JSON design remains byte-identical; current source/runtime/cohort/ready status lives in separate preparation artifacts under `cmake-build-director/brightness2-validation/` rather than rewriting the preregistration.

All six actual video streams report 24000/1001 and width at least 1920. Lord of War and Sicario explicitly signal BT.709. Arrival, Ratatouille, Walter Mitty and The Revenant omit some colour fields. Before candidate measurements, model predictions or new ratings, the user chose **explicit BT.709 limited-range SDR interpretation** for those four SDR/Blu-ray releases instead of requiring replacements. The observed fields, release evidence and authorization are retained in `source-colour-amendment.json`, SHA-256 `e5dc6bbe3275db46ae806f2f3a7d87cd6201fdb9cfce4af9460043546954b2a9`. This is an assumption supplementing missing signalling, not an assertion that absent tags were independently verified. Contradictory HDR/wide-gamut/full-range signalling remains a failure. No source bytes or framing are modified by the amendment.

New isolated tools preserve all old studies and pinned implementations:

- `brightness2_sources.py`: serial full-file hashes, existing NVDEC full-film cut/content ingestion, explicit source-family ledger, fixed hash-ranked separated windows, exact 144-frame presentation timing and source-only crop checks.
- `brightness2_models.py`: old-label-only five-title CV and final fitting on the declared 33 candidates, followed by model/parameter freeze before fresh measurements.
- `brightness2_prepare.py`: exact 144-frame native rendering, four-cell common HDR10 metadata, full-frame/timing/presentation deduplication, neutral hash schedule, all-frame measurement and private prediction commitments. Measurement replays each native SDR source window against its render-time hash and checks source metadata before/after; it does not silently pair candidates with a changed reference.
- `brightness2_review.py/.lua`: a real, separately identified critic-only session, complete normal-speed loop required before a definite verdict, pause-preserving switching, optional post-verdict issues and append-only save/resume. All sealed private artifacts are byte-hashed before review without parsing model predictions into the viewer.
- `brightness2_analyze.py`: completion barrier before opening predictions, enforced pre-review analysis-code hash, exclusive ratings lock and byte snapshot before unsealing, exact hierarchical metrics and unknown-outcome sensitivity. No automatic analysis at review completion.

The user also asked whether training from scratch on all gathered data could solve fitting. That is a valid future experiment, but historical preferences, slider choices, synthetic damage and explicit usability are different targets and cannot be flattened into invented good/bad labels. No combined-data recipe change was authorized; this study retains the locked old-33-label procedure, and fresh film labels remain holdout evidence.

Isolated actual-mpv checks passed full-loop gating, paused-seek/fast-play bypass rejection, preserved paused switching time and explicit saved usable/skipped rows. The critic-only GPU surface was captured on prior fixture media; no new validation stimulus or user rating was exposed. Ready-gate mutation and incomplete-analysis checks confirmed that changed prediction bytes block review and progress does not parse even deliberately non-JSON private prediction fixture bytes. Synthetic analysis exercised GO, MISS, INCOMPLETE, all-uncertain INCONCLUSIVE and raw-logit loss of 1000 without clipping. Evidence is in `checks/verification.json`; these are fixture results, not human study labels.

### Ten-bit ingestion compatibility correction

The first registered film, Lord of War, completed with the existing eight-bit NV12 path. The next file exposed an actual FFmpeg 8 CUDA-scaler incompatibility: planar `yuv420p10le` is not an accepted CUDA output format in this build. `ingest_films.py` now requests supported `p010le`, downloads P010, then explicitly converts to right-aligned planar ten-bit Y before the unchanged cut/content analysis. The eight-bit filter string and all cut thresholds remain unchanged.

A real three-frame Sicario decode proved that the converted planar luma exactly matches the downloaded P010 luma codes shifted by six bits. The completed eight-bit source record was preserved through an explicit checkpoint migration, with its original checkpoint and old/new helper hashes retained; no failed ten-bit record was reused. Evidence: `checks/cuda-ingest.json` and `sources-before-cuda-format-fix.json`. This corrects decoding format compatibility, not the model, stimulus-selection criteria or source colour interpretation.

## Ready blinded session

Preparation completed. The six full sources contributed 1,067,381 decoded frames to source-only ingestion. The deterministic cohort contains twelve 144-frame windows, two per title, with no technical replacements. All old-label-only final model fitting completed before fresh candidate measurements: sixty old-title CV fits, four final fits and one fixed old-data prevalence constant. The final model file is SHA-256 `5b84393dd79f94d9b8c57fd9a15720e421ec9bf4f6667a2e95f55c9a591cd68d`.

All 48 nominal cell renders passed Main10/PQ/BT.2020/limited-range, mastering/light SEI, geometry and timing checks. Complete delivered-frame identity collapsed 15 cell aliases, producing **33 unique candidates across 12 shots**. This is 33 usability judgments, zero A/B preference trials and no hidden repeats; deduplication is exact identity, not a human perceptual tie.

Every delivered candidate was measured on all 144 frames: **4,752 candidate frames** against 1,728 aligned original SDR frames. The feature decoder matches the frozen training-measurement tool hash. Each original SDR window was re-decoded and byte-matched to its render-time reference before measurement. All **165 procedure/candidate scores** were independently reconstructed from the retained per-frame features and frozen parameters, with zero logit difference. Only counts and verification outcomes were disclosed; no fresh score, ordering or expected verdict was shown to the user.

The exact media, models, features and predictions were sealed before any human rating and copied serially with byte verification to `G:/state-aware/brightness2/`. The published ready loader validates every media hash and all private commitment hashes before review. The actual `Start review.cmd --progress` invocation passed and reported **0/33 rated**, with no preference trials. No analysis of prospective human outcomes has occurred.

**User review is now required.** Open `G:/state-aware/brightness2/Start review.cmd`. The session README documents a/r/u/s, full normal-speed loop viewing before definite verdicts, pause/time-preserving switching, optional issues, explicit skip/uncertainty and save/resume. Keep the same HDR display/player/room conditions. Leave `key/` closed until all judgments are complete, and notify the assistant afterward; the viewer does not unseal results automatically.

Readiness evidence is `cmake-build-director/brightness2-validation/readiness.json`; opaque score replay is `checks/prediction-replay.json`; player/scorer fixture evidence is `checks/verification.json`. The final private receipt binds all study artifacts and the exact review/analysis source hashes. Do not edit those implementations or rerender/rebind the panel after review starts. New outcome analysis must use the declared completion barrier, ratings-byte freeze and operational research-only decision rules.

## User-approved review amendment 01

After 12 of 33 candidate judgments, the user reported no per-shot terminal feedback and asked to remove the full-loop viewing requirement. Progress was intact: four shots were complete, v05 had two of three judgments, and the raw log contained 16 rows including revisions. The ratings were locked during the change and their bytes were preserved.

The viewer now accepts self-paced usable/reject verdicts without minimum viewing time or a complete-loop gate. New rows record `viewing_policy: self_paced`; earlier rows retain their viewing evidence. The launcher reports saved progress on start, before each incomplete shot, and after each shot closes. It also checks that a reported completed shot contains every expected verdict.

Media, manifest, candidate identities, models, features, predictions, cohort, render provenance, protocol, colour amendment, analysis code and prior ratings were unchanged. The new review-code hashes and `key/review-amendment-01.json` are bound by the updated freeze receipt. An actual mpv fixture saved immediate usable/reject verdicts and completed a shot. The real launcher reports 12/33 judgments. Prospective analysis must disclose that later judgments used the self-paced viewing procedure.

## Completed prospective result

All 33 unique candidates received terminal verdicts: 14 usable, 15 reject, 3 uncertain, 1 skipped. The locked analysis ran once after the completion barrier, under the ratings lock with a frozen byte copy of the log (`key/results.json`, `key/ratings-frozen.jsonl`).

**Status: INCONCLUSIVE.** The observed screen passed: primary-minus-constant macro log-loss −0.0614 and Brier −0.0420. All six titles had at least one definite verdict; four improved (Lord of War, Ratatouille, Sicario, Walter Mitty) and two worsened (Arrival +0.408, The Revenant +0.090). Sicario's improvement rests on a single definite candidate (v09, rejected); its other three candidates are uncertain. The fixed-panel guard failed: allowing the four unknown verdicts either outcome gives log-loss bounds [−0.0557, +0.0430] and Brier [−0.0396, +0.0078]. Sicario's three uncertain candidates drive most of that range. Under the frozen rule this is not GO and not MISS.

| Procedure | Definite macro log-loss | Brier | Accuracy | Top-choice usable / reject / uncertain |
| --- | ---: | ---: | ---: | --- |
| Bounded dense mean (primary) | 0.632 | 0.208 | 79.2% | 10 / 0 / 2 |
| Bounded sparse mean | 0.630 | 0.218 | 70.8% | 10 / 0 / 2 |
| Bounded dense extrema | 0.590 | 0.202 | 73.6% | 10 / 0 / 2 |
| Unbounded dense mean | 0.660 | 0.234 | 68.1% | 10 / 0 / 2 |
| Old-data constant | 0.693 | 0.250 | 50.0% | ties |

Comparators are diagnostic only; none replaces the primary after results.

**Control-cell pattern (descriptive; aliased cells share one judgment):** budget 1.1 / AMP 700 — 11 reject, 1 uncertain; 1.1 / 1500 — 3 usable, 6 reject, 2 uncertain, 1 skipped; 1.6 / 700 — 3 usable, 8 reject, 1 uncertain; 1.6 / 1500 — 10 usable, 0 reject, 2 uncertain. Every learned procedure top-selected only usable or uncertain candidates. A fixed brightest-cell rule would have matched that here, so this panel does not show the learned critic adds value over the brighter setting; brightness1's b06 (only 1.1/1500 accepted) shows the brightest cell is not universally safe. Two optional issues were recorded: one highlights too dim, one skin oversaturated; empty issue lists remain unreported, not clean.

Limits: one reviewer, six title clusters, a convenience pool, four colour-tag-interpreted sources, and a mid-review switch to self-paced viewing after 12 judgments. No deployment, threshold or model selection follows.

