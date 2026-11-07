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
