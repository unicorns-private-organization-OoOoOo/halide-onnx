# Brightness1: crossed-control calibration protocol

## Question

For the same shot, does preference for a larger average-light allowance depend on the highlight endpoint, and vice versa? Which candidate renders are usable without correction, and what problems does the viewer report?

This prepares evidence for a scene-aware director and Loupe. It does not select a fixed shipping setting, train a policy, measure preference repeatability, or establish generalization.

## Frozen design

- All twelve source windows from `G:/state-aware/retest1/new/shots.json`: six title groups, two shots each. These were previously rated. This is calibration material, not a fresh holdout.
- No source was added or removed according to its measured brightness response or the earlier preference picks.
- Four cells per shot:

| Cell | Budget factor | AMP_MAX |
|---|---:|---:|
| b0a0 | 1.1 | 700 |
| b0a1 | 1.1 | 1500 |
| b1a0 | 1.6 | 700 |
| b1a1 | 1.6 | 1500 |

- Fixed configuration: `D>J>V`, GAIN 1.6, deband floor 4, E_MULT 1, LOOK 1.25, all existing v4 protections enabled, WHITE=shot. Original source interval, crop and six-second frame sequence stay the same across cells; output width is 1920.
- Every cell starts with the same reset policy. JD4 and shot-white are coupled to the controls, so realized detail and white estimates need not be identical. The experiment measures the **total effect through the existing pipeline**, not a luminance-only operation with downstream quantities artificially matched.
- Reference white remains 203 nit and the native linear channel ceiling remains 1000 nit. AMP_MAX 1500 is a nominal tone endpoint, not permission for 1500-nit output.

The exact input plan was written before rendering: `cmake-build-director/brightness1-plan.json`, SHA-256 `906423a514210717469c61552023d062f06322f6361ef8e983faa82b617a8bd3`. The session preserves those bytes as `key/protocol.json`.

Budget 1.0 and a three-level response curve are outside this experiment. The two-by-two design was chosen over a six-way top choice because the following comparisons directly elicit conditional preference directions.

## Four planned comparisons per shot

1. Budget 1.6 versus 1.1 at AMP_MAX 700.
2. Budget 1.6 versus 1.1 at AMP_MAX 1500.
3. AMP_MAX 1500 versus 700 at budget 1.1.
4. AMP_MAX 1500 versus 700 at budget 1.6.

The plan has 48 nominal renders and 48 planned edges. Shot order, within-shot comparison order, candidate labels, A/B assignment and initially displayed side are randomized with seed 202611071 and retained in the realized manifest. Temporal starts are not randomized; switching preserves playback position and pause state.

No parameters, source titles, earlier ratings or critic findings appear in the preference UI.

## Stimulus identity and blinding

- Decode each source window once; retain its raw-frame SHA-256, original source metadata, native/tool/code digests and full commands privately.
- Use the existing HDR10 encoding path. All alternatives within a shot receive identical mastering-display and maximum-across-candidate light metadata.
- Check every candidate's Main10/PQ/BT.2020/limited-range signalling, mastering/light SEI, dimensions, frame count and full presentation-time sequence.
- Decode every delivered frame to 10-bit planar YUV and hash the complete sequence. Identical delivered pixels with matching timing and presentation metadata form one stimulus class. File identity or sampled frames alone are not sufficient.
- A unique stimulus is copied under a neutral filename; its parameter aliases stay in `key/render.json`.
- An edge whose endpoints are the same stimulus requires no human trial. If multiple planned edges reduce to the same unordered pair of unique stimuli, show that pair once and map its answer back with the correct orientation. Do not multiply its statistical weight.
- Pixel identity, a human perceptual tie, and no judgment are different outcomes.

Per-frame white logs are retained privately for diagnostics. They are not used to match candidates or adjust the primary comparisons: white is downstream of the manipulated controls.

## Review: two strictly separated passes

### Pass 1 — preference

Complete all shown comparisons before any diagnostic checklist appears. Responses are explicit **A**, **B**, **same**, or **skip**. Both sides must have loaded before A/B/same can be submitted. Skip is a completed task with no judgment, not a tie.

The question is which version is preferred for this shot. A winner can still need correction; choosing it does not certify it as usable. Each confirmed response is saved immediately and bound to the exact manifest. Preferences are not quietly revised after diagnostic prompting.

### Pass 2 — candidate critique

Each unique candidate receives one explicit status:

- **Usable:** acceptable for this shot without requiring correction.
- **Reject:** would want this candidate corrected or would not use it.
- **Uncertain:** viewed, but cannot decide usability.
- **Skipped:** no assessment.

Untouched candidates remain **unreviewed**, never implicitly usable. Optional issue annotations include directions such as highlights too dim/too bright, blacks lifted/crushed, whites shifting colour, oversaturation, and detail too sharp/too soft. **Other requires a nonblank description.** Missing annotations mean not reported, not absence of a problem.

A pair winner may be rejected in this pass. That is a valid preference among imperfect alternatives, not automatically a task failure. Explicit critic revisions append history; confirmed partial work survives quitting and resumes. Unsubmitted draft edits are not converted into labels.

The viewer preserves existing player/display settings. Keep Windows HDR, display brightness, room conditions and player/ReShade settings consistent; no automated display calibration or setting change is implied.

## Predeclared analysis

`brightness_analyze.py --root SESSION --progress` reports completion without opening the private mapping. Full analysis refuses to run until every shown preference and unique candidate has a terminal response, including explicit skips.

After completion, publish:

- Per-shot four-edge directions: higher setting preferred, lower preferred, perceptual tie, identical outputs, or skipped/missing.
- Four-cell usability matrix, including shared stimulus IDs and issue directions/text.
- Conditional-direction cross-tabs for budget at the two AMP_MAX values, and AMP_MAX at the two budgets: observed reversals, strict-preference versus tie, stable strict directions, tie at both, structural identity, and unevaluable comparisons.
- Six title-grouped summaries retaining both shots; equal-title response fractions with explicit evaluable denominators. Reused trials are counted once as elicited observations.
- Binary usability difference-in-differences only where all four cells have definite usable/reject statuses. Uncertain/skipped/unreviewed values are not coded as rejection.

A single observed reversal is qualitative context dependence, not a reliable latent preference reversal or a cardinal utility interaction. Stable direction does not prove no interaction. There is no significance test, winner threshold, learnability threshold, automatic training or shipping decision.

## Implementation and verification

- Renderer: `tools/state_aware/render_brightness.py`, reusing the existing decode, native render, HDR10 mux and probe helpers.
- Review: `brightness_review.py` and `brightness_review.lua`; legacy slider/pair viewers and earlier rating trees are unchanged.
- Analysis: `brightness_analyze.py`; private mappings and protocol bytes are validated before interpretation.
- Resume pins the plan, executable/tool/code hashes, media identities and realized schedule. It refuses mismatched reuse and refuses rerendering a session once rating rows exist.
- Ready verification is published only after the delivered media checks finish. The public viewer checks the ready manifest binding and media hashes before launching.

Pre-production checks passed: 23 targeted regression tests; an actual four-cell HDR10 smoke with full delivered-pixel deduplication and byte-identical manifest on resume; actual mpv preference/critic UI checks including unseen-side rejection, structured Other text, blank-text refusal, issue-preserving revisions, partial save/quit/resume, and no implicit label for untouched candidates. Automated smoke ratings are isolated under `cmake-build-director/brightness-validation`, not the user session.

Session artifacts live under `G:/state-aware/brightness1/`: public manifest/media/verification, separate `ratings/`, and private `key/`. The exact final counts are recorded by `verification.json`; do not infer human ties from any reduction in trial count.

## Ready session

The completed render produced 39 unique delivered candidates and 36 shown A/B trials across all 12 shots. Nine planned edges had identical delivered endpoints; three further edge comparisons reused an already shown unique pair. These reductions are stimulus identity, not human ties.

Public manifest SHA-256: `41f052857395b0eb6cdef8ee649281a922510a5e6387395e6f535868614509a3`. Initial A/B display sides are 18 each. All 12 decoded source-window hashes match the prior retest windows. All 48 cell aliases, full-frame timing identities and private white logs were checked. Earlier rating-file hashes were unchanged; no human brightness1 rows were created during preparation.

Start/resume: `G:/state-aware/brightness1/Start review.cmd`. The launcher was exercised against an already-completed isolated fixture, not the unrated user session. The analysis progress command reports 0/36 preferences and 0/39 critiques at handoff. See the session README for keys and explicit response meanings.

## Post-preparation integrity audit

A clean seeded reconstruction matched all 36 trial records field-for-field, including IDs, order, A/B assignments and initial sides. It also matched all 39 candidate labels/digests, 48 edge links, shot order and all critic initial positions. This is stronger than checking only the 18/18 initial-side count. No renderer resume or rerender was run against the study for this audit.

The older critic-resume warnings were already resolved before preparation: the launcher passes full saved issue records, Lua preserves them when a verdict is revised, and confirmed rows are appended before quitting. The owned GUI smoke process exited successfully. A new opt-in regression now exercises this through real headless mpv and checks the retained Other text and revision history, without opening a desktop window.

One genuine future-resume gap was fixed: source size/mtime alone did not establish that the cached decoded window was still current. Reuse now re-decodes the exact source interval and compares its complete raw SHA-256, frame count, height and frame rate. A real black-to-white video replacement with preserved file size and mtime was accepted before the fix and rejected afterwards; an unchanged decoded window was accepted. The existing 23 regressions and both opt-in real-media regressions passed.

The ready study's media, manifest, keys and verification were not changed, and the audit wrote no study ratings. Its original render remains pinned to the original code: a byte-exact renderer snapshot and audit evidence are retained under `cmake-build-director/brightness-resume-audit/`. The updated renderer deliberately cannot silently reuse the old checkpoint under a new code hash. **Continue using Start review.cmd normally; no rerender or re-rating is required.**

Opt-in checks are in `test_brightness_integration.py`. Set `BRIGHTNESS_INTEGRATION=1` and provide `BRIGHTNESS_FFMPEG`, `BRIGHTNESS_FFPROBE`, `BRIGHTNESS_MPV`, and `BRIGHTNESS_TEST_MEDIA`. The source test uses FFmpeg libx264 encoding and the existing CUDA decode path; the mpv test is headless. All test files and labels are isolated from the study.

## Comparison-switch update

The user reported a brief flick when switching A/B on the same frame. The viewer previously opened the destination at its beginning and issued a second seek from `file-loaded`. The Lua viewer now sets the target timestamp in mpv's `on_load` hook, before decoding starts, and restores the prior pause state only after `playback-restart`. It clears the temporary start offset once ready so loops still cover the whole clip. A near-end switch is bounded to the last frame rather than starting beyond EOF.

No media, manifest, candidate identities, session JSON or rating format changed. The existing Python launcher loads the updated Lua when the next player window opens; a player already open retains its loaded script. No active review process was interrupted. A short decoder-loading pause can remain: this removes the opening-frame/second-seek path, not all possible display or decoder latency.

Verification used isolated real mpv instances: paused 2.000-second switching returned to 2.000; near-end 5.958-second switching retained that frame; running playback resumed; full-clip looping restarted before one second rather than at the saved two-second offset. Before/after video screenshots on an isolated gpu-next/D3D11 player using identical stimuli were pixel-identical. The same switching regression passed on a delivered 24000/1001-fps study clip. Fifteen review/integration tests passed, including saved-issue resume; no test wrote study ratings. Evidence is under `cmake-build-director/brightness-switch-check/`.

The error paths are also covered by an actual headless-player regression: switching to a missing destination and a native rejection of the start-time option both exit with code 2, not the test watchdog's code 3. The Python launcher reports the failure; earlier preference bytes and confirmed critic issue history remain intact, and no verdict is recorded for the failed destination. The near-EOF/full-loop regression passed alongside these checks. No production viewer change or study restart was needed for this additional coverage; it does not claim recovery from an arbitrary OS/decoder hang that emits no event.

## Completed review — 2026-11-09

Both passes are scored. The existing `brightness_analyze.py` completed with all media/manifest/protocol bindings valid: **36 unique preference judgments, 39 latest unique-candidate judgments, 12 shots and six title groups**. No additional ratings, renders or model fitting were performed. The prior protocol and thresholds were not revised after seeing the answers.

### Coverage and response types

- Preferences: 19 strict A/B choices and 17 perceptual ties; no skips. These are 36 elicited observations, not 48 independent factorial edges.
- Candidate usability: 17 usable, 16 reject, six uncertain, no skipped/unreviewed candidates. The raw critique log has 40 rows because b08/c04 was explicitly revised from usable to reject; the latest verdict is used and history retained.
- Nine shots have at least one explicitly usable candidate. The remaining three (b03, b09, b12) are entirely uncertain, not entirely rejected. No shot has every unique candidate rejected.
- **Zero issue annotations were submitted.** The optional empty lists mean unreported, not no damage. These results supervise general usability, not specific skin/white/black/colour/detail failure causes.

### Usability at each control combination

One cell entry per shot. Aliased cells share a single original judgment: the table does not represent 48 independent assessments.

| Budget factor | AMP_MAX | Usable | Reject | Uncertain |
|---:|---:|---:|---:|---:|
| 1.1 | 700 | 0 | 9 | 3 |
| 1.1 | 1500 | 6 | 3 | 3 |
| 1.6 | 700 | 3 | 6 | 3 |
| 1.6 | 1500 | 8 | 1 | 3 |

The default cell (1.1/700) was rejected on all nine shots with definite verdicts; its other three verdicts are uncertain. The 1.6/1500 cell was usable on eight shots but rejected on b06, where only 1.1/1500 was usable. This is calibration evidence for candidate- and shot-dependent acceptance, not authorization to ship a stronger constant or proof that a model generalizes. No rejection is assigned a brightness, clipping or tint cause without an annotation.

### Conditional preference counts

Each row covers the same twelve shots. An identical-output edge is structural equality, not a human tie. Three pair responses are reused across equivalent edges; do not pool all table entries as independent votes.

| Conditional change | Higher preferred | Lower preferred | Perceptual tie | Identical outputs |
|---|---:|---:|---:|---:|
| Budget 1.1 → 1.6 at AMP 700 | 3 | 0 | 4 | 5 |
| Budget 1.1 → 1.6 at AMP 1500 | 3 | 1 | 5 | 3 |
| AMP 700 → 1500 at budget 1.1 | 4 | 1 | 6 | 1 |
| AMP 700 → 1500 at budget 1.6 | 6 | 1 | 5 | 0 |

Equal-title fractions exclude structural identities and preserve explicit denominators:

| Conditional change | Evaluable titles | Higher / lower / tie |
|---|---:|---|
| Budget 1.1 → 1.6 at AMP 700 | 4 | 50.0% / 0.0% / 50.0% |
| Budget 1.1 → 1.6 at AMP 1500 | 5 | 30.0% / 10.0% / 60.0% |
| AMP 700 → 1500 at budget 1.1 | 6 | 41.7% / 8.3% / 50.0% |
| AMP 700 → 1500 at budget 1.6 | 6 | 50.0% / 8.3% / 41.7% |

### Per-shot results, with both shots retained per title

Preference codes: H higher setting preferred; L lower preferred; T perceptual tie; I identical delivered outputs. Usability codes: U usable; R reject; ? uncertain. Cell order is 1.1/700, 1.1/1500, 1.6/700, 1.6/1500.

| Title / shot | Budget @700 | Budget @1500 | AMP @1.1 | AMP @1.6 | Four-cell usability |
|---|---|---|---|---|---|
| Blade Runner 2049 / b09 | I | I | T | T | ? / ? / ? / ? |
| Blade Runner 2049 / b12 | I | I | T | T | ? / ? / ? / ? |
| Inside Out 2 / b02 | I | T | H | H | R / U / R / U |
| Inside Out 2 / b10 | H | H | T | H | R / R / U / U |
| Into the Spider-Verse / b01 | H | H | H | H | R / R / U / U |
| Into the Spider-Verse / b07 | H | L | I | H | R / R / U / U |
| The Batman / b03 | I | I | T | T | ? / ? / ? / ? |
| The Batman / b06 | I | T | L | T | R / U / R / R |
| Top Gun: Maverick / b04 | T | H | T | H | R / U / R / U |
| Top Gun: Maverick / b11 | T | T | T | T | R / U / R / U |
| Wonka / b05 | T | T | H | H | R / U / R / U |
| Wonka / b08 | T | T | H | L | R / U / R / U |

### Conditional changes and cross-task disagreements

- Budget direction: one observed reversal (b07), one strict-versus-tie change, two stable strict directions, three ties at both settings, five shots involving a structural identity.
- AMP direction: one observed reversal (b08), three strict-versus-tie changes, three stable strict directions, four ties at both settings, one shot involving a structural identity.
- **b07 contains a strict preference cycle**: c01 preferred to c02 (p005), c02 to c03 (p006), and c03 to c01 (p007). c01 aliases both lower-budget cells. A deterministic scalar ordering cannot satisfy all three observations. The reported budget reversal must therefore not be sold as clean evidence of a stable taste interaction. Preserve these judgments as noisy/context-dependent diagnostics rather than discarding or rewriting them.
- Four strict A/B winners were later rejected. In p003/b06, p005/b07 and p016/b08 the opposing candidate was usable: these are cross-task discordances, not merely choices between two bad options. In p033/b01 both candidates were rejected.
- Four perceptual ties have split usable/reject statuses (p001, p010, p011, p028). The preference and acceptability tasks remain separate targets; no winner/tie is converted into a usability label.
- Binary usability difference-in-differences is defined on nine shots: -1 on b06 and 0 on the other eight. It is undefined on the three all-uncertain shots, not filled with zero. This is a different endpoint from preference interaction.
- These are previously rated calibration shots and single judgments. No p-value, learnability threshold, fresh-holdout claim, cardinal utility interaction or shipping winner is inferred.

### What this changes for Loupe and the director

1. **Retain a joint, scene-conditioned action space.** Budget and amplitude can produce different acceptance sets; do not assume the best value of each can be added independently. The single reported preference reversals remain diagnostics, not stable laws.
2. **Keep relative taste and usability distinct.** A future critic can model pairwise preference and candidate acceptability/uncertainty separately. If a director gives usability priority over a relative preference, that is an explicit policy design decision rather than a label rewrite.
3. **Do not call global rejection a named defect.** All semantic-damage targets remain unlabelled here. Existing diagnostics can be audited for association with usability; that would not validate their skin/tint/clipping meanings without corresponding human labels.
4. **Next offline work:** audit the existing Loupe measurements on these delivered candidate identities against the two separate targets, with title-grouped evaluation and diagnostic reporting for the cycle/discordances. Report rejected-selection risk and abstention coverage separately from preference accuracy. Do not remove uncertain samples, identities or contradictions to manufacture a stronger result. No new rating round is needed merely to interpret this session; no automatic training is started by this report.

An identity-aware data package was prepared without fitting: `key/calibration.json` has 39 unique candidate records, 36 unique pair records, all 48 parameter aliases, structural identity edges, latest usability labels with uncertain binary targets left null, and explicitly unlabelled defect-specific targets. It is data preparation, not a trained critic.

### Artifacts and exact scored inputs

- `G:/state-aware/brightness1/key/results.json`: existing predeclared scorer output, including per-shot matrices and title summaries.
- `key/completion-audit.json`: separate consistency diagnostics and input digests; does not overwrite the predeclared results.
- `key/calibration.json`: unique-candidate/pair calibration package and target/evaluation contract.
- Raw preferences SHA-256: `f6e05688e7188b7a35d20c746a131c313aa6ea5b5fa6767d6766b40fa9febb33` (36 rows).
- Raw critic SHA-256: `b8f25b2550bcfc03aa4a31e10d83a4350d896843c4b6a751556931330b1a63dd` (40 rows, 39 latest candidate verdicts).
- Manifest and protocol hashes remain those stated above. Both raw logs and all media were left unchanged.

## Frozen Loupe transfer audit — 2026-11-09

The completed audit used the existing v5 GP, linear Bradley–Terry, linear Plackett–Luce and elementwise-quadratic Plackett–Luce models without fitting. All 39 unique delivered candidates and 36 judgments were retained. The 17 perceptual ties remain separate from the 19 strict preferences; uncertain usability and contradictory cross-task judgments were not rewritten.

### Frozen-model results

| Model | Strict agreement | Strict log-loss | Equal-title strict agreement | Top usable mass | Top reject mass | Top uncertain mass | Title-macro usability concordance |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| GP | 9/19 | 0.7070 | 56.57% | 5 | 4 | 3 | 0.50 |
| Linear BT | 9/19 | 0.7102 | 56.57% | 5 | 4 | 3 | 0.50 |
| Linear PL | 12/19 | 0.7136 | 57.29% | 7.5 | 1.5 | 3 | 0.85 |
| Quadratic PL | 6/19 | 0.8277 | 45.71% | 3 | 6 | 3 | 0.40 |

Top selection mass sums to 12 shots per model. Exact top ties split one shot's mass equally among tied unique candidates; fractions are not additional observations or probabilities of usability. GP selection uses mean pairwise win probability against the other candidates in that shot: an audit-defined, candidate-set-dependent Borda aggregation. Linear PL's half usable/half rejected selection on b06 is an unresolved feature collision, not a clean usable choice.

Strict title-macro metrics cover five evaluable titles. Usability concordance first averages definite usable/reject pairs within each shot, then equally averages evaluable shots within each title, then equally averages the five evaluable titles; it is not pooled pair accuracy. Three wholly uncertain shots remain uncertain, not successful abstentions. The rankers have no calibrated usability head or abstention policy.

Every model's strict log-loss exceeds the constant p=0.5 baseline, 0.6931. Linear PL has better directional agreement and rejected-selection diagnostics here, but this small, already-reviewed calibration transfer does not select a model or establish a shipping gate. Exact training-title overlap is empty; franchise relatedness remains. The 17 human ties are reported separately in `results.json`, not converted into a three-class tie likelihood.

### Confirmed measurement blind spot

The frozen feature contract is 17 source-relative features, averaged over three 640-pixel-wide samples at frames 0, 48 and 96. Original SDR frames use the recorded source start/crop and matching output geometry; source-derived masks are reused across candidates. Six pairs of distinct delivered videos have identical sampled pixels and identical feature vectors.

A separate, serial full-resolution decode compared all 144 delivered frames per candidate using SHA-256 of yuv420p10le pixels. All six pairs are identical at the frozen sample positions. Their differences occur only after frame 96:

| Shot | Candidate pair | Latest usability verdicts | Different full-resolution frames |
| --- | --- | --- | --- |
| b06 | c01 / c02 | usable / reject | 99–143, 45 frames |
| b11 | c01 / c02 | reject / reject | 132–143, 12 frames |
| b11 | c03 / c04 | usable / usable | 132–143, 12 frames |
| b08 | c02 / c04 | reject / reject | 142–143, 2 frames |
| b02 | c01 / c02 | usable / usable | 112–143, 32 frames |
| b10 | c01 / c04 | reject / reject | 118–143, 26 frames |

For b06, a model receiving only these frozen features cannot distinguish the usable candidate from the rejected one. This is not a GP probability-direction or Borda bug, and it is not caused by downsampling at the three sampled times: the full-resolution frames at those times are also identical. It does not prove why the user rejected c02, nor explain all strict-preference errors. The other five pairs have matching usability verdicts; merely distinguishing encoded videos is not itself a quality improvement.

### Other diagnostic limits

- No skin-region pixels were detected in any sampled frame for seven of the 12 shots; three shots had no near-white mask pixels. These are unavailable region measurements, not evidence of absent skin/white defects.
- Exact score decomposition on b10 shows `neutral_lightness` favoring rejected candidates enough to outweigh the opposing contrast contribution. This explains the frozen model margin, not a human defect judgment or a causal claim about brightness.
- Candidate-indexed frozen-scaler checks identify b03/c01 and c02 above seven standard deviations on `sky_hue_gain`, and all four b01 candidates above ten on `highlight_clip`. Both usable and rejected b01 candidates share the extreme clipping descriptor. Extrapolation is not an automatic reject rule, and the descriptor's name does not validate a clipping defect.
- Usability labels do not identify semantic damage: all issue lists remain unreported. Relative preference and acceptability still require separate treatment.

### Execution and retained evidence

The executed tool is `tools/state_aware/audit_brightness_loupe.py`. Its extraction/scoring command, run from the scene-director checkout, was:

```text
python -u -B tools/state_aware/audit_brightness_loupe.py --session G:/state-aware/brightness1 --baseline cmake-build-director/loupe-pixels-v5 --output cmake-build-director/brightness1-critic-audit-v1
```

`cmake-build-director/brightness1-critic-audit-v1/` contains `contract.json`, the session snapshot, sampled arrays, `features.json`, `features.npz`, `manifest.json`, `results.json`, `candidate-domain.json`, `collision-frame-audit.json` and `verification.json`. The last three files are supplementary analysis records, not outputs automatically regenerated by the extraction/scoring CLI.

Verification replayed all 144 frozen trial predictions with exactly zero difference, checked the 39-by-17 feature archive against JSON, replayed the three first-shot feature vectors exactly, and independently checked GP win-probability orientation and top-tie selection mass. Full-frame collision evidence is separate from the three-frame feature audit. Raw rating, manifest and frozen-model digests remained unchanged. No native render, fitting, new ratings or shipping-default change occurred.

Pixel arrays were freshly prepared in this run using the existing decoder's identity/shape/dtype cache contract, then byte-hashed. The CLI validates feature/snapshot and sampled-array hashes on reuse; it regenerates `results.json` rather than treating that file as an immutable cached input. `verification.json` separately records completed output hashes. Do not describe the decoder's generic pre-existing cache reuse as independently authenticated against an earlier trusted payload manifest.

### Proposed next goal — approval required

Repair Loupe's full-shot measurement coverage before changing or fitting a model. Analyze every delivered frame of the same 39 candidates against aligned original SDR, retain per-frame and region-availability diagnostics, and trace the six collisions rather than averaging unseen footage away. Establish what happens to b06's usable/reject distinction, including any remaining resolution/quantization loss; preserve the frozen three-frame result as the baseline. Do not claim that denser coverage alone fixes preference or acceptability prediction.

This proposed goal requires an explicit Y/N answer before implementation. It excludes new renders, human ratings, model fitting, new control policies and shipping changes. A separate subsequent goal can address preference versus usability modeling only after this coverage result is reported and approved.

## Full-shot coverage repair — approved 2026-11-09

The user answered **Y** to the scoped coverage repair above. This goal measures every frame of the existing 39 candidates against the 12 original SDR windows, with no fitting, model predictions, rendering, new ratings or policy changes. The frozen three-frame audit remains an immutable baseline. Approval does not extend to another goal.

### Measurement contract

`tools/state_aware/audit_brightness_coverage.py` reuses the frozen decoder commands, removing only the leading sparse `select` filter and changing the frame limit. Seek, crop, colour conversion, quantization, CPU decode settings and passthrough timing remain unchanged. Each SDR window supplies the recorded 144 frames; candidate decoding requests up to 145 frames but requires exactly 144 complete frames of bytes, detecting short or extra-frame candidates. Decodes are serial; temporary raw arrays are local read-only memmaps, bounded to one shot and removed afterward.

The 640-pixel analysis width and all 17 `loupe.feature_vector` definitions remain unchanged. SDR linearization and source masks run once per source frame, shared across that frame's candidates. Identical normalized candidate pixels within a frame may reuse the same computed measurement. Full temporal coverage does not mean native-resolution spatial analysis.

Per-frame records retain legacy feature values, normalized-pixel hashes, luminance diagnostics, region pixel counts and explicit feature availability. Missing interpreted values are null, not zero-error evidence. Skin colour/lightness requires a nonempty face-rectangle mask; skin hue and chroma require chromatic support in both reference and candidate. Sky colour/lightness requires its source mask, while sky hue also requires chromatic support. Neutral colour/lightness and near-white tint require their respective source masks. Detector errors fail the run; a successful zero-face result is an observation, not proof that no face exists.

Valid-only means/minima/maxima report the number of valid frames; means weight valid frames equally, not by region area. Candidates may have different valid frame sets. Collision deltas therefore use the intersection of valid frames for each feature. Even there, candidate-dependent chromatic masks can cover different pixels. A mean or maximum of per-frame percentiles is not a pooled full-shot percentile.

The six collisions are traced through pinned native-resolution YUV frame hashes, fresh all-frame RGB48 analysis pixels, frozen linear-nit conversion, raw features and jointly available feature deltas. Native hashes are retained verified evidence from the earlier audit, not freshly repeated native decodes. Magnitude, visibility and the cause of human rejection remain distinct; feature names are not semantic defect labels.

Nominal frame times are exact `index / rate`: ten shots use 24000/1001 and two use 24/1. They are not invented original-source PTS. Source metadata and frozen sample pixels are checked; this pass does not recompute the original native SDR-window hash.

### Execution and acceptance

```text
python -u -B tools/state_aware/audit_brightness_coverage.py --session G:/state-aware/brightness1 --baseline cmake-build-director/brightness1-critic-audit-v1 --output cmake-build-director/brightness1-fullshot-v1
```

The output directory must contain the approved `contract.json` and no completed or partial outputs. Frozen model files are hashed from `cmake-build-director/loupe-pixels-v5` without loading or scoring them. The tool checks pinned baseline artifacts, sampled arrays, feature code and decoder/detector binaries, plus current media/rating identities and source metadata before and after measurement.

Acceptance requires all 1,728 SDR frames and 5,616 candidate frames; exact pixel parity at frames 0, 48 and 96 for all 51 streams (153 comparisons); exact feature and diagnostic parity at those positions for all 39 candidates (117 comparisons each); six complete collision traces; and unchanged protected inputs. Static review found no material implementation defect; runtime success is recorded separately below, not inferred from that review.

Outputs under `cmake-build-director/brightness1-fullshot-v1/`: `features.json` retains complete time series and collision measurements; `features.npz` stores ordered candidate IDs, frame indices, 39×144×17 legacy feature values and matching availability flags; `summary.json` retains valid-only summaries, region coverage and collision loss stages; `manifest.json` pins provenance; `verification.json` records exercised acceptance and output hashes.

### Completed coverage result

The real-media run **passed** on all 12 shots / 39 candidates: 1,728 source frames and 5,616 candidate frames. All 153 pixel, 117 feature and 117 diagnostic anchor comparisons matched the frozen three-frame audit exactly. Source masks were evaluated once per frame (1,728 times); identical candidate pixels within a source frame allowed 4,835 unique feature/diagnostic computations while retaining all 5,616 candidate-frame records. The ordered feature/availability archive round-tripped exactly. Protected audit, model, code, tool, sampled-array, media and rating identities remained unchanged; source metadata matched before and after.

All six old collisions are resolved in the dense measurement representation. For each pair, every native-different frame remains different in normalized RGB48 pixels, frozen linear-nit conversion and at least one jointly available feature. No entire differing frame was lost at those stages. This does not mean downsampling or the 17 features preserve every spatial difference.

| Shot | Pair | Recorded usability | Native-different frame interval | Native-different frames | Frames with jointly available feature differences |
| --- | --- | --- | --- | ---: | ---: |
| b06 | c01 / c02 | usable / reject | 99–143 | 45 | 45 |
| b11 | c01 / c02 | reject / reject | 132–143 | 12 | 12 |
| b11 | c03 / c04 | usable / usable | 132–143 | 12 | 12 |
| b08 | c02 / c04 | reject / reject | 142–143 | 2 | 2 |
| b02 | c01 / c02 | usable / usable | 112–143 | 32 | 32 |
| b10 | c01 / c04 | reject / reject | 118–143 | 26 | 26 |

Their legacy-zero-filled full-shot mean vectors also differ in all six cases. Those means are retained for representation comparison only; they were not passed to the frozen rankers or promoted to a new model contract. Five pairs have matching usability verdicts, so distinguishing them does not itself demonstrate better acceptability prediction.

**b06 remains the consequential case.** Its first difference is frame 99, nominally 4.129125 seconds at 24000/1001 fps. The rejected c02 minus usable c01 frame-mean luminance difference reaches +3.561960 nits at frame 101, while its full-shot mean difference is only +0.052211 nits. The largest analysis-pixel RGB-channel difference is 56.755502 nits. These are values under the frozen colour-conversion assumptions, not native-resolution peaks, measured display output or proof of visibility. The small whole-shot mean should not erase the larger localized differences.

### Region availability after dense sampling

| Shot | Skin-mask frames in old 3 samples | Skin-mask frames in all 144 | White-mask frames in old 3 samples | White-mask frames in all 144 |
| --- | ---: | ---: | ---: | ---: |
| b06 | 1 | 25 | 3 | 144 |
| b03 | 0 | 0 | 0 | 12 |
| b07 | 1 | 82 | 3 | 144 |
| b09 | 0 | 0 | 1 | 62 |
| b11 | 2 | 102 | 3 | 123 |
| b08 | 0 | 2 | 0 | 42 |
| b05 | 3 | 108 | 3 | 118 |
| b12 | 0 | 0 | 0 | 0 |
| b02 | 0 | 18 | 3 | 144 |
| b04 | 1 | 92 | 3 | 114 |
| b10 | 0 | 0 | 3 | 144 |
| b01 | 0 | 0 | 3 | 142 |

Dense sampling recovers some previously unseen face-region evidence in b08 and b02, and near-white evidence in b03 and b08. Five shots still have no detected skin-mask support anywhere; b12 still has no white-mask support. They remain unavailable measurements rather than clean outcomes.

In b06, all 25 detected skin-region frames occur before the divergent interval; the last two are frames 97 and 98. **There is no skin support during frames 99–143.** Its available skin-feature deltas are consequently zero on the earlier identical frames, not evidence of preserved skin during the changed tail. The frozen skin/sky regions are heuristics, not semantic segmentation; no skin, tint, clipping or other human defect label is inferred.

### Decision and handoff

Full-shot measurement coverage is repaired and verified in the separate audit path. The old sparse result and implementation remain frozen for reproducibility. No general claim of improved critic accuracy, calibrated usability, perceptual flicker detection or native-resolution quality follows from this measurement repair. No model was scored/fitted, no render or rating was added, and no shipping default changed.

`interpretation.json` is the separate post-run analysis record, pinned to the output summary and verification hashes. It contains the six representation traces, old-versus-dense region coverage and the b06 caveats; it is not automatically emitted by the measurement CLI. All per-frame data remain in `features.json` / `features.npz` rather than being replaced by aggregate means.

Any next model experiment requires a new explicit Y/N. The concrete candidate is a small title-held-out comparison using predeclared full-shot summaries and availability, with relative preference and candidate usability evaluated separately. Keep uncertain verdicts unlabelled for binary usability, retain preference ties and contradictions, fit scaling/regularization only inside training-title folds, and compare with training-only constants/simple baselines. Do not treat this already-reviewed six-title calibration set as a fresh holdout or deploy a winner automatically. That experiment has **not** started.

## Title-held-out critic experiment — approved 2026-11-09

The user authorized the small-model comparison after the coverage report. The experiment is fixed before fitting in `cmake-build-director/brightness1-critic-experiment-v1/contract.json` (SHA-256 `1bfe317acb5f902075ca1c4e7958ac8c3d1831eea7039336c51a46fb03697eba`). This is a predeclared analysis of previously inspected calibration data, not a fresh preregistered holdout. Input data and old models remain immutable; no new rendering, decoding, ratings, control policies or shipping changes are authorized.

### Fixed procedures and targets

| Procedure | Frames summarized | Statistics for each of the 17 features | Columns |
| --- | --- | --- | ---: |
| `sparse_mean` | 0, 48, 96 | valid mean, valid fraction | 34 |
| `dense_mean` | all 144 | valid mean, valid fraction | 34 |
| `dense_extrema` | all 144 | valid mean, minimum, maximum, valid fraction | 68 |

Unavailable summaries remain null until training-only imputation. The sparse procedure is newly fitted with the same availability-aware treatment as the dense procedures; it is not the historical frozen GP/BT/PL baseline. Extrema may retain brief differences that means dilute, but do not retain temporal order or duration. Added correlated columns also change ridge geometry; differences between procedures cannot be attributed solely to temporal extrema.

Each representation trains two independent linear models:

- **Preference:** shared candidate utility, with `P(B>A) = sigmoid(u(B)-u(A))`, no intercept, A=0/B=1/same=0.5. Ties impose a soft equality constraint, not a three-class tie likelihood. Keep all 36 unique judgments, including the strict cycle and cross-task discordances.
- **Usability:** sigmoid of candidate features plus an unpenalized intercept, usable=1/reject=0. The six uncertain verdicts remain null, excluded from usability fitting and preprocessing, but retained in held-out predictions and selection diagnostics. They may contribute to preference training when they have preference judgments.

Baselines are constant preference probability 0.5 and the training-title/shot-weighted usable prevalence. No parameter-cell aliases count as additional candidates or judgments.

### Leakage-safe fitting and weighting

All six title groups are outer holdouts in turn. Each outer training set uses inner title holdouts to select ridge strength from 0.1, 1 and 10. The largest value within absolute 1e-12 of the minimum inner loss wins. Inner preference selection uses all-pair soft cross-entropy; usability selection uses definite-label log-loss. Empty validation titles are omitted with an explicit reason, never assigned zero loss. No additional all-data final model is fitted.

For each task and each inner/outer training partition, preprocessing uses only its unique labeled training candidates: pair endpoints once for preference, definite candidates for usability. Missing values use the unweighted observed-training median. Entirely unobserved columns are dropped. Population mean/standard deviation is then computed after imputation; columns with standard deviation at most 1e-12 are dropped. Candidate features are standardized before taking preference differences, preserving pair antisymmetry. No held-out candidate values, held-out labels, outlier clipping or outcome-dependent feature selection enter training. If no preference columns survive, the exact model is zero utility / probability 0.5.

The objective reuses the existing `loupe_choice.objective_gradient` stable weighted cross-entropy with zero built-in penalty, then adds `lambda/2 * ||slopes||²`; the usability intercept is not penalized. Optimization uses analytic-gradient L-BFGS-B, 1,000 iterations maximum, gtol 1e-8 and ftol 1e-12. Failure or invalid values stops publication.

Training observations receive equal total weight per eligible title, then equal weight per eligible shot within that title, then equal weight per observation within that shot. Preprocessing's equal-candidate weighting is distinct and deliberate. Metric weights are recomputed on each eligible metric subset using the same hierarchy. Blade Runner has only preference ties and uncertain usability: preserve its outer predictions but report strict/definite-usability metrics as null. Batman's b03 contributes no usability observations; Spider-Verse contributes no tie observations. Strict preference, definite usability and tie-specific macro metrics each have five evaluable titles, with different eligible sets; all-pair soft cross-entropy has six.

### Fixed reporting and limits

Primary reports are strict-preference and definite-usability hierarchical title-macro log-loss, alongside per-title and observation-pooled results. Preference ties have separate absolute probability deviation and soft cross-entropy. Usability adds Brier score and fixed-0.5 accuracy. Both accuracy measures give half credit to model probability ties within 1e-12, matching the earlier audit's convention. Cross-entropy is evaluated from logits without probability-clipping ceilings.

Within each shot, rank all unique held-out candidates using the appropriate head's raw utility/logit. Top ties within 1e-12 divide one shot's mass equally; report usable, reject and uncertain mass separately, including all-uncertain shots. This is a selection-risk diagnostic, not a deployed policy, abstention gate or conversion between preference and acceptability probabilities.

Report every declared procedure against the constant and sparse comparators, including per-title primary-loss deltas and counts improved/worse/tied. No post-result feature/grid changes, significance claim, pooled winner selection or deployment follows from this small six-title comparison. Retain derived designs, all inner/outer training IDs, scalers, coefficients, convergence, lambda losses and row-level held-out predictions. Verify split isolation, exact prediction coverage, hierarchical weights, sparse anchor parity and independent parameter replay before recording completion.

### Execution and verification

The runner is `tools/state_aware/experiment_brightness_critic.py`; training-only aggregation/preprocessing/fitting is in `brightness_critic_model.py`, reusing the existing choice objective without changing the frozen Loupe implementation.

```text
python -u -B tools/state_aware/experiment_brightness_critic.py --coverage cmake-build-director/brightness1-fullshot-v1 --audit cmake-build-director/brightness1-critic-audit-v1 --output cmake-build-director/brightness1-critic-experiment-v1
```

The output must be fresh except for the pinned contract. All inputs are local measurement/snapshot files; no media decodes are performed. `designs.json` / `designs.npz` retain ordered summaries and nulls, `fits.json` retains every reused inner/outer fit, `results.json` retains all predictions, metrics, selection mass and comparisons, and `manifest.json` / `verification.json` retain input/output hashes and executed invariants. No partial output is silently deleted or reused.

Before cohort fitting, a deterministic synthetic check verified the core's median/scale rules, unchanged fit parameters after held-out feature perturbation, preference antisymmetry, null support summaries and zero-dimensional preference model. Independent objective-gradient residuals were below 1e-8 for preference and 1e-9 for usability. These checks exercise the implementation, not predictive performance on brightness1.

### Completed experiment result

The fixed comparison completed with all six outer title folds, 306 retained inner/outer fits, and no post-result refitting or contract change. The runner independently replayed 312 held-out candidate scores, 276 observation predictions and 495 inner validation losses; maximum prediction difference was 5.69e-14. A separate analysis replayed all 306 fits' unique-candidate medians, retained columns, population scaling, hierarchical weights and training objectives. Maximum objective difference was 3.34e-16; maximum independently computed final gradient magnitude was 1.90e-6. All optimizers reported convergence under the frozen criteria. Input hashes and sparse feature/availability anchors passed.

#### Relative preference

| Procedure | Strict correct credit / 19 | Strict macro accuracy | Strict macro log-loss | All-pair macro soft CE | Human-tie macro mean abs(p−0.5) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Constant 0.5 | 9.5 | 50.00% | 0.693147 | 0.693147 | 0 |
| Sparse means | 13 | 63.33% | 0.684713 | 0.686524 | 0.001363 |
| Dense means | 16 | 71.67% | 0.652316 | 0.667851 | 0.010478 |
| Dense means + extrema | 16 | 71.67% | 0.625335 | 0.644252 | 0.025228 |

Strict metrics cover 19 observations / eight eligible shots / five titles. All-pair soft CE covers all 36 observations / 12 shots / six titles; tie metrics cover 17 observations / ten shots / five titles. Dense means improve strict loss over sparse means on three titles and worsen it on two. Dense extrema improve it on four and worsen it on one, though the Wonka difference versus sparse is only −0.000071. Dense procedures move further away from 0.5 on human ties; the table does not hide that cost. This supports further investigation of dense preference measurements, not a selected or independently validated winner.

Full six-title strict-preference log-loss, with equal eligible-shot weighting inside each title:

| Held-out title | Constant | Sparse means | Dense means | Dense extrema |
| --- | ---: | ---: | ---: | ---: |
| Blade Runner 2049 | not evaluable | not evaluable | not evaluable | not evaluable |
| Inside Out 2 | 0.693147 | 0.681228 | 0.601213 | 0.496424 |
| Into the Spider-Verse | 0.693147 | 0.664468 | 0.624673 | 0.546430 |
| The Batman | 0.693147 | 0.704079 | 0.801606 | 0.842317 |
| Top Gun: Maverick | 0.693147 | 0.684605 | 0.536259 | 0.552389 |
| Wonka | 0.693147 | 0.689186 | 0.697830 | 0.689115 |

Blade Runner's tie predictions remain in the all-pair/tie reports, despite having no strict preference observations. Batman's strict choice is wrong under all three learned procedures; greater aggregate agreement does not erase that failure. The b07 preference cycle and all cross-task disagreements were retained unchanged.

#### Candidate usability

| Procedure | Macro log-loss | Macro Brier | Macro fixed-0.5 accuracy |
| --- | ---: | ---: | ---: |
| Training-only prevalence constant | 0.702539 | 0.254688 | 43.33% |
| Sparse means | 23.030681 | 0.302043 | 46.67% |
| Dense means | 8.728926 | 0.295579 | 52.50% |
| Dense means + extrema | 0.770497 | 0.270116 | 51.67% |

All usability metrics cover 33 definite candidates / nine shots / five titles. The six uncertain candidates retain null targets and held-out predictions. **No learned usability procedure beats the training-only constant in macro log-loss or Brier.** The large losses are actual stable logit losses, not overflow, a failed optimizer or a reporting cap. No output probabilities were clipped to disguise them.

Full six-title definite-usability log-loss, with equal eligible-shot weighting inside each title:

| Held-out title | Constant | Sparse means | Dense means | Dense extrema |
| --- | ---: | ---: | ---: | ---: |
| Blade Runner 2049 | not evaluable | not evaluable | not evaluable | not evaluable |
| Inside Out 2 | 0.700964 | 0.663076 | 0.679780 | 0.654324 |
| Into the Spider-Verse | 0.700964 | 112.340505 | 40.852907 | 1.070226 |
| The Batman | 0.724474 | 0.765251 | 0.731770 | 0.757640 |
| Top Gun: Maverick | 0.693147 | 0.692037 | 0.689552 | 0.683369 |
| Wonka | 0.693147 | 0.692536 | 0.690620 | 0.686926 |

Exact retained-parameter attribution identifies the dominant extrapolation failure. In the Spider-Verse holdout, sparse `highlight_clip:valid_mean` is −0.044395 on usable b01/c04, versus a training range −0.000007774 to 0 and training standard deviation 0.000002805. Its standardized value is about −15,828; that one term contributes −448.084 to a total usable logit −446.507. The predicted usable probability is about 1.21e-194 despite the usable verdict. Dense means still place usable b01/c02 around −8,068 training standard deviations on this descriptor; its term contributes −162.436 to a total logit −161.208.

Dense extrema's different geometry and selected lambda 10 reduce the corresponding failure, but do not make usability beat its constant baseline. This is an exact model-score explanation, not an explanation of human rejection and not validation of a clipping defect: `highlight_clip` is a near-maximum plateau-fraction descriptor. No offending feature was deleted, clipped or rescaled after seeing the result. Relative ranking and absolute acceptability remain distinct failure surfaces.

#### Top-selection risk and the b06 failure

| Procedure | Preference-head usable mass | Preference-head reject mass | Usability-head usable mass | Usability-head reject mass |
| --- | ---: | ---: | ---: | ---: |
| Constant | 4.666667 | 4.333333 | 4.666667 | 4.333333 |
| Sparse means | 6.5 | 2.5 | 7.5 | 1.5 |
| Dense means | 8 | 1 | 8 | 1 |
| Dense means + extrema | 8 | 1 | 8 | 1 |

Every row/head additionally retains three uncertain-shot mass, for a total of 12. Fractions split exact top ties; they are not extra observations. Top-ranking diagnostics do not establish trustworthy usable probabilities or a reject threshold.

Both dense heads top-select **rejected b06/c02**, not usable c01. Sparse models tie c01 and c02 because their sparse summaries are identical. The dense usability probabilities are c01=0.552852 versus c02=0.553088 for means, and c01=0.583886 versus c02=0.591548 for extrema. Complete coverage removes the representational collision but does not learn the desired usability distinction. Skin evidence remains unavailable in that pair's changed interval; no new semantic cause is inferred.

### Decision after this experiment

Do not deploy a usability classifier, acceptability gate or new director policy. Retain dense preference prediction as promising calibration evidence only; all declared procedures and failures remain reported. No all-data model or selected shipping winner was produced, and no new renders or ratings were requested.

`interpretation.json` records the separate saved-fit replay, all six title metrics, aggregate comparisons, exact largest-loss contributions and b06 predictions, pinned to the completed output hashes. It does not modify `results.json` or automatically run a second experiment.

The proposed next goal is a separately frozen **extrapolation-safe usability preprocessing comparison** under the same title-held-out rules: use a predeclared bounded transform rather than allowing a near-constant training descriptor to generate arbitrarily large logits, retain all features/verdicts, compare with the current procedures and constant baseline, and report remaining b06 ranking errors. This is a new experiment, not an in-place correction of these results; explicit Y/N is required before implementation or fitting. No deployment is authorized.

## Bounded usability preprocessing — approved 2026-11-09

The user authorized the follow-up and asked to be notified if human pair review is needed beforehand. **No new review is required to run or interpret this comparison.** Existing completed usability verdicts evaluate this numerical intervention; uncertain labels remain unknown. Contradictions are not re-rated merely to agree with a model. A future blind generalization/perceptual or deployment question would require its own scope and explicit review request.

The new contract was frozen before bounded fitting at `cmake-build-director/brightness1-critic-bounded-v1/contract.json`, SHA-256 `c8e4d7160f45ad006cad08bc1aaa74221e789e268825297aae814d2ae07518bf`. This is an adaptive diagnostic chosen after v1's failure, not fresh validation. V1 code, artifacts, labels, feature matrices and predictions remain immutable.

### Fixed intervention

For each inner/outer usability fit, retain v1's unique definite-training-candidate median imputation, population mean/std and all-unobserved/near-constant column rule. Transform every retained standardized column with `h(z) = 3 * tanh(z / 3)`, using the same fitted preprocessing at validation/test time. The bound 3 is fixed, not searched. There is no recentering, rescaling or second column selection after tanh, and no special case for the offending `highlight_clip` descriptor.

Use the same three fixed representations, six outer titles, hierarchical training/validation weights, unpenalized intercept, optimizer settings and inner lambda grid 0.1/1/10. Select lambda anew inside the bounded procedure. Fit usability only; compare with pinned v1 same-representation and constant predictions, without refitting those models. No all-data final fit, preference fit, media decoding/rendering, new rating or shipping change.

Retain macro/pooled raw-logit loss, Brier and fixed-0.5 accuracy; per-title eligible denominators; null metrics for Blade Runner; and tie-split usable/reject/uncertain top-selection mass over all 39 candidates / 12 shots. Store every held candidate's prebound features, bounded features, exact logit terms and separate intercept, plus per-column ranges and counts above `abs(z)>3`. The fixed descriptive near-saturation threshold is `abs(h)>=0.99*3` (approximately `abs(z)>=7.94`); it is not a tuned parameter. Report all b01 and b06 scores, rankings and probabilities without inventing semantic failure labels.

Bounding columns is not a claim that logits lie within ±3: `abs(logit-intercept) <= 3*sum(abs(beta))`. Tanh changes moderate values and effective ridge geometry as well as extreme leverage. It can collapse extreme distinctions; small training scales can still create sharp transitions near their means. It does not make training preprocessing robust to changed training data or guarantee usability correctness. For a known-usable candidate, `1-p(usable)` is the model's rejection probability, not a repeated-sampling false-rejection rate.

### Execution contract

```text
python -u -B tools/state_aware/experiment_brightness_bounded.py --source cmake-build-director/brightness1-critic-experiment-v1 --output cmake-build-director/brightness1-critic-bounded-v1
```

The new runner is isolated; it imports unchanged preprocessing, weighting, objective and metric helpers rather than modifying them. A synthetic check established identical fit parameters after changing held-out values to magnitude 1e100, transformed absolute values at most 3, finite scores, independent gradient residual 1.86e-10, and a valid intercept-only model. That invariance concerns a fixed training fold; changing an inner-validation candidate may legitimately change validation loss and lambda selection.

Runtime acceptance requires input/old-output hash preservation, JSON/NPZ design identity, actual-fold training ID/median/scale/weight replay, all-fit objective replay, nested loss/lambda replay, every held candidate exactly once, explicit uncertain targets, fixed feature bounds and exact additive attribution checks. `fits.json`, `results.json`, `manifest.json` and `verification.json` retain the complete experiment; no source artifact is overwritten.

### Completed bounded result

The fixed run passed: 153 bounded usability fits, 117 held-out candidate predictions, 99 definite-observation predictions and 225 inner validation losses were replayed. Training-only median/scale/mask/weight reconstruction and direct objective replay passed for every fit; maximum objective difference was 2.23e-16 and maximum candidate-score replay difference was zero. The largest independently computed gradient magnitude was 1.15e-6 (reported diagnostically, not a separate stationarity acceptance threshold). Every transformed coordinate stayed within ±3. A separate aggregation replay matched 108 pooled/macro metric values to within 2.23e-16. The parent synthetic checks are retained in `interpretation.json`; they are not claimed as an embedded runner test.

All old inputs/code/results remained unchanged. No preference models or old usability models were refitted, and no all-data model, new rating, media render/decode or shipping change occurred.

| Procedure | Previous unbounded macro log-loss | Bounded macro log-loss | Bounded macro Brier | Bounded macro accuracy |
| --- | ---: | ---: | ---: | ---: |
| Pinned prevalence constant | 0.702539 | 0.702539 | 0.254688 | 43.33% |
| Sparse means | 23.030681 | 0.584320 | 0.202234 | 65.00% |
| Dense means | 8.728926 | 0.673835 | 0.238234 | 66.67% |
| Dense means + extrema | 0.770497 | 0.759567 | 0.255392 | 61.67% |

The two mean-based bounded procedures beat the constant on macro log-loss and Brier. Extrema does not: its large Inside Out 2 error offsets gains elsewhere. Every bounded procedure improves constant log-loss on four evaluable titles and worsens it on one; the worsened title and magnitude differ. These are adaptive results on the same previously inspected calibration labels, not independent evidence selecting a winning procedure.

Full held-title bounded usability log-loss (five definite-label evaluation titles; Blade Runner predictions retained without a labeled metric):

| Held-out title | Constant | Bounded sparse | Bounded dense mean | Bounded extrema |
| --- | ---: | ---: | ---: | ---: |
| Blade Runner 2049 | not evaluable | not evaluable | not evaluable | not evaluable |
| Inside Out 2 | 0.700964 | 0.650342 | 0.617170 | 1.219857 |
| Into the Spider-Verse | 0.700964 | 0.256158 | 0.590319 | 0.530938 |
| The Batman | 0.724474 | 0.603478 | 0.716604 | 0.701680 |
| Top Gun: Maverick | 0.693147 | 0.729126 | 0.674987 | 0.658094 |
| Wonka | 0.693147 | 0.682495 | 0.770096 | 0.687266 |

#### Extreme leverage removed, remaining errors retained

For usable b01/c02 and c04, sparse `highlight_clip:valid_mean` still has standardized value about −15,828, but its transformed value is −3. Its bounded-fit logit contribution is −0.748631 rather than the old −448.083644. Dense means similarly transform approximately −8,068 to −3; the new contribution is −0.041197 rather than about −162.436. Coefficients and selected lambdas also changed during the declared bounded training procedure, so this is not a claim that the contribution reduction comes solely from transforming a held-out value.

Predicted usability for these two known-usable b01 candidates is now 0.913844 / 0.912528 for sparse means, 0.637469 / 0.648455 for dense means, and 0.712872 / 0.726517 for extrema. Full rejection probabilities and exact additive terms are retained. These successes do not validate the descriptor's clipping semantics or establish a repeated-sampling false-rejection rate.

Errors remain: bounded sparse's largest candidate loss is usable b04/c03 at p(usable)=0.275087; bounded dense mean's is usable b06/c01 at 0.157158; bounded extrema assigns rejected b02/c03 p(usable)=0.955707 (loss 3.116923). A finite feature bound prevents unbounded extrapolated leverage, not mistaken judgments or confidence.

#### b06 is still unresolved

| Candidate | Recorded verdict | Sparse logit / p(usable) | Dense-mean logit / p(usable) | Extrema logit / p(usable) |
| --- | --- | --- | --- | --- |
| c01 | usable | −0.381942 / 0.405658 | −1.679527 / 0.157158 | 0.088367 / 0.522077 |
| c02 | reject | −0.381942 / 0.405658 | −1.651665 / 0.160884 | 0.277747 / 0.568994 |
| c03 | reject | −0.746832 / 0.321512 | −2.025672 / 0.116534 | −0.166259 / 0.458531 |

Sparse still ties c01/c02 because it never observes their differing tail; its favorable aggregate result is not a reason to restore sparse temporal coverage. Both dense procedures still place rejected c02 first. Dense means reject all three at the frozen 0.5 threshold, including usable c01; extrema accept both c01 and rejected c02.

Across all shots, bounded sparse top-selection mass is 8.5 usable / 0.5 rejected / 3 uncertain; each dense procedure is 8 usable / 1 rejected / 3 uncertain. The sparse half-unit is the unresolved b06 tie, not a clean usable selection. Three uncertain shots are not successful abstentions. No policy or threshold is deployed from these diagnostics.

### Decision and human-review handoff

The bounded intervention removes the observed extreme-logit failure and improves the two mean-based usability procedures on these labels, but does not resolve b06 or establish a generalizable critic. Preserve all declared outcomes and stop tuning this run. The final `interpretation.json` pins its source results/verification and retains synthetic evidence, metric replay, all six title outcomes, complete b01/b06 predictions and remaining worst-case errors.

**No human review is needed now or to complete this experiment.** Do not reopen the old b06 judgments merely because the model disagrees. The recommended next decision is to design a fresh blind validation protocol on new shots/titles before claiming generalization or choosing a shipping policy, rather than continue adapting to this small cohort. That later stage would need human usability review and separate authorization before preparing stimuli. No new protocol, render set, ratings request or experiment has been started; ask explicit Y/N first and remind the user of the review requirement at that point.

## Prospective validation handoff

The user subsequently authorized protocol preparation and chose fresh full-film titles. The completed design is [brightness2-validation-protocol.md](brightness2-validation-protocol.md), with its pinned JSON companion. It requires six additional qualifying SDR feature films; all 25 canonical groups in the current 42-file film inventory are already exposed. No trailers or old-title windows are substituted. The later review has at most 48 unique usability judgments and no preference-pair pass. Design preparation did not fit models, render media or request ratings; source/cohort/prediction locks and preparation authorization remain required.

