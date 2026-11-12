# Resume: brightness2 ready for 33 blinded usability judgments

## Current stop point

The user completed both passes of `G:/state-aware/brightness1/`. The existing scorer accepted **36 unique preference judgments and 39 latest candidate verdicts** across 12 shots / six titles. Results: 19 strict choices, 17 perceptual ties; 17 usable candidates, 16 rejected, six uncertain. One explicit critique revision is retained in the 40-row raw log. No further review is required to finish this experiment.

At the four parameter cells, usable/reject/uncertain counts are: 1.1/700 = 0/9/3; 1.1/1500 = 6/3/3; 1.6/700 = 3/6/3; 1.6/1500 = 8/1/3. Counts are per-shot cells with aliases, not 48 independent judgments. The stronger combination is not universally acceptable: b06 only accepts 1.1/1500. Three shots are entirely uncertain, not rejected. There is one observed budget-direction reversal and one AMP-direction reversal; the former is part of a strict three-candidate preference cycle on b07. Do not infer a stable latent interaction from it.

Preference and usability remain separate: four strict winners were rejected later, three against usable opponents and one between two rejects. Four perceptual ties have split usable/reject statuses. All issue lists are empty: **defect-specific labels are unreported, not negative**. No interpretation of why a candidate was rejected has been invented.

Full results and per-shot/title tables are in the completed-review section of [brightness1-protocol.md](docs/research/brightness1-protocol.md). `key/results.json` is the predeclared output; `key/completion-audit.json` retains consistency diagnostics; `key/calibration.json` contains 39 identity-aware candidate records and 36 unique pair records, with aliases, uncertainty and contradictions preserved. No models were trained, no new renders/ratings were launched, and no shipping defaults changed.

The frozen Loupe transfer audit is also complete. No models were fitted: GP and linear BT agree with 9/19 strict choices, linear PL with 12/19, and quadratic PL with 6/19. All four strict log-losses exceed the constant p=0.5 baseline. Top rejected-selection mass is 4, 4, 1.5 and 6 shots respectively, with three uncertain shots retained separately for every model. These are calibration diagnostics, not model selection or a validated usability gate.

A confirmed coverage failure precedes model changes: the three-frame extractor samples frames 0, 48 and 96. Six distinct-video pairs are identical at those times and in their feature vectors. Full-resolution comparison found that b06/c01 (usable) and c02 (reject) differ only at frames 99–143, all after the last sample. This establishes an invisible usable/reject distinction, not its semantic cause or an explanation of every preference error. Seven shots also have no detected skin mask in the sampled frames; missing regions are not clean-defect evidence.

The report is in the frozen-audit section of [brightness1-protocol.md](docs/research/brightness1-protocol.md#frozen-loupe-transfer-audit--2026-11-09). Tool: `tools/state_aware/audit_brightness_loupe.py`. Evidence: `cmake-build-director/brightness1-critic-audit-v1/verification.json`, `results.json`, `candidate-domain.json` and `collision-frame-audit.json`. All 144 frozen trial predictions replayed exactly, the feature archive and first-shot replay matched, and full-frame collision hashes were checked. No training, rerendering, new human review or shipping change occurred.

**The explicitly approved full-shot coverage goal is complete.** `tools/state_aware/audit_brightness_coverage.py` measured all 1,728 original SDR frames and 5,616 candidate frames. All 153 pixel, 117 feature and 117 diagnostic comparisons at frozen frames 0, 48 and 96 matched exactly. Evidence is under `cmake-build-director/brightness1-fullshot-v1/`: `features.json`, `features.npz`, `summary.json`, `manifest.json`, `verification.json` and the post-run `interpretation.json`. Per-frame masks were shared across candidates; protected models, media, ratings and frozen audit remained unchanged. No model predictions/fitting, new renders/ratings or policy changes occurred.

All six old collisions are now distinguishable at every native-different frame through RGB48, linear nits and jointly available features: b06 45 frames, both b11 pairs 12 each, b08 2, b02 32 and b10 26. All six complete legacy mean vectors differ too, but no model was evaluated on those changed inputs. b06's usable/reject distinction starts at frame 99 (4.129125 seconds); its frame-mean luminance delta reaches 3.561960 nits at frame 101 versus a whole-shot mean delta of only 0.052211 nits. None of b06's 25 detected skin-region frames overlaps the divergent interval 99–143: skin evidence there remains unavailable, not clean. Five shots still lack detected skin support throughout; b12 also lacks white support.

The full-shot report is appended to [brightness1-protocol.md](docs/research/brightness1-protocol.md#full-shot-coverage-repair--approved-2026-11-09). Coverage is repaired in this separate measurement path, not a validated critic or shipping policy. The user has now explicitly authorized the small title-held-out experiment below; no new human review is needed.

**The authorized title-held-out critic experiment is complete.** Frozen contract: `cmake-build-director/brightness1-critic-experiment-v1/contract.json`, SHA-256 `1bfe317acb5f902075ca1c4e7958ac8c3d1831eea7039336c51a46fb03697eba`. Three linear procedures (sparse means 34D, dense means 34D, dense means/extrema 68D) and constant baselines were evaluated with six outer title folds, inner lambda selection and training-only preprocessing. All 306 fits, 312 candidate scores, 276 observation predictions and 495 inner losses are retained/replayed. Separate independent replay matched all training preprocessing/weights/objectives; maximum objective difference 3.34e-16. No all-data final model, media changes, new ratings or shipping changes.

**Result:** dense preference models match 16/19 strict choices versus sparse 13/19. Strict macro log-loss: constant 0.693147, sparse 0.684713, dense mean 0.652316, dense extrema 0.625335. Batman worsens and tie deviations increase; this previously inspected six-title calibration is not a fresh independent test or a selected winner.

**Usability fails its baseline:** macro log-loss constant 0.702539, sparse 23.030681, dense mean 8.728926, extrema 0.770497; all learned Brier scores are worse too. Retained score attribution shows the Spider-Verse holdout's `highlight_clip:valid_mean` reaching roughly −15,828 training standard deviations for sparse and −8,068 for dense means. Near-constant training scaling creates enormous wrong logits on usable b01 candidates; losses are stable true logit losses, not overflow or clipped reports. Both dense heads also top-select rejected b06/c02 above usable c01. Coverage repair was necessary, not sufficient.

Tools: `tools/state_aware/brightness_critic_model.py` and `experiment_brightness_critic.py`. Evidence: `cmake-build-director/brightness1-critic-experiment-v1/{designs.json,designs.npz,fits.json,results.json,manifest.json,verification.json,interpretation.json}`. Complete six-title metrics, weighting/uncertainty caveats and failure analysis are appended to `docs/research/brightness1-protocol.md`. No post-result refits, clipping or feature removal occurred.

**The authorized bounded usability comparison is complete.** Frozen contract: `cmake-build-director/brightness1-critic-bounded-v1/contract.json`, SHA-256 `c8e4d7160f45ad006cad08bc1aaa74221e789e268825297aae814d2ae07518bf`. New isolated tool `tools/state_aware/experiment_brightness_bounded.py` applies fixed `3*tanh(z/3)` after unchanged training-only preprocessing, to every retained feature, without subsequent recentering/scaling/selection. Same three representations and six nested outer title folds. All 153 fits, 117 candidate predictions, 99 definite-observation predictions and 225 inner losses replayed; transformed absolute coordinates at most 3, maximum objective replay error 2.23e-16, candidate replay error zero. Old artifacts/code untouched; no old-model/preference refits, all-data model, new media/ratings or shipping changes.

Bounded usability macro log-loss: sparse means 0.584320, dense means 0.673835, extrema 0.759567 versus constant 0.702539. Sparse/dense means also beat constant Brier; extrema does not. Each improves constant log-loss on four of five evaluable titles, but sparse worsens Top Gun, dense mean worsens Wonka and extrema worsens Inside Out 2 markedly. The extreme Spider-Verse feature is bounded (z≈−15,828/−8,068 becomes −3), so huge false-reject logits disappear. However sparse still ties usable b06/c01 and rejected c02; both dense models still rank rejected c02 first. Sparse aggregate strength does not justify returning to its known temporal blindness. This remains adaptive calibration, not an independently validated winner.

Evidence under `cmake-build-director/brightness1-critic-bounded-v1/`: contract, fits, results, manifest, verification and interpretation JSON. The interpretation retains external synthetic heldout-perturbation proof, independent aggregate-metric replay (108 values within 2.23e-16), full six-title table, b01/b06 predictions and remaining worst errors. Full report appended to `docs/research/brightness1-protocol.md`. No post-result transform/grid changes were made.

**Fresh blind-validation design and preparation are complete.** The six supplied films are Lord of War (2005), Sicario (2015), Arrival (2016), The Secret Life of Walter Mitty (2013), The Revenant (2015), and Ratatouille (2007). The original provisional intake is retained at `cmake-build-director/brightness2-validation-plan/source-intake.json`; completed technical registration, cohort, models, renders and readiness are under `cmake-build-director/brightness2-validation/`. The immutable original design JSON remains SHA-256 `a951ff5b7ce0b61b5bf04add3e1bcb105e61f89e101384a017e78ab487db50af`; its initial sources-required status is superseded by the separately bound ready receipt, not rewritten.

Locked design: six new title/family groups × two separated 144-frame shots × four existing budget/AMP cells; at most 48 unique usability judgments after full-frame deduplication, zero preference pairs, no hidden repeats. Primary `bounded_dense_mean`; bounded sparse/extrema, unbounded dense and old-training prevalence are diagnostic comparators. After separate preparation authorization, choose lambdas using only the five old label-bearing titles and refit on the 33 old definite candidates, freeze weights before fresh features, then commit all exact-stimulus predictions before any review. Fixed title/shot/candidate weighting and conservative missing-outcome GO/MISS/INCONCLUSIVE rules are research screens, never deployment permission.

Protocol verification: 23 pinned inputs unchanged; source/exclusion and old training identities checked; deterministic separated-pair sampling checked on synthetic metadata; missing-label log-loss/Brier extrema matched all eight synthetic resolutions; per-title bounds normalized with 1/(2*Kshot), global bounds equal the mean of six titles. Evidence: `cmake-build-director/brightness2-validation-plan/verification.json`. No new fits, source decodes, renders, stimuli or ratings occurred. Later preparation requires a real critic-only session identity and skipped/unknown-aware analysis, not fabricated preference completions.

**Brightness2 preparation passed.** All six source files were fully hashed and ingested serially: 1,067,381 decoded frames. Twelve deterministic 144-frame windows across six independent title groups passed CFR, cut-margin, crop and separation checks with zero technical replacements. The user-approved missing-colour-metadata interpretation amendment remains bound at SHA-256 `e5dc6bbe3275db46ae806f2f3a7d87cd6201fdb9cfce4af9460043546954b2a9`; source bytes are unchanged. A ten-bit CUDA ingestion compatibility fix uses P010 download then planar luma conversion, with exact code parity evidence and preserved completed eight-bit checkpoint.

Final models were frozen on the old 33 definite brightness1 candidates only: 60 old-title CV fits plus four final fits, with one old-data prevalence constant. `models.json` SHA-256 `5b84393dd79f94d9b8c57fd9a15720e421ec9bf4f6667a2e95f55c9a591cd68d`; no fresh candidate feature or label entered fitting. All 48 native cell renders passed Main10/PQ/BT.2020/limited-range, per-keyframe mastering/light SEI, frame-count and timing checks. Full delivered-frame deduplication produced **33 unique candidates across 12 shots**, hence 33 usability judgments and zero preference trials. All 4,752 candidate frames were measured against 1,728 original SDR frames using the frozen training-analysis decoder; source-window replay matched render-time bytes. All 165 fresh procedure/candidate scores were independently replayed with zero logit difference and sealed without disclosure before human review.

**The ready session is published at `G:/state-aware/brightness2/`.** User launcher: `Start review.cmd`; README contains controls and blinding instructions. The actual launcher with `--progress` passed and reported **0/33 rated**, no preference trials. Models, media, feature/prediction hashes and review/analysis code are bound in `key/freeze-receipt.json`; published media/private artifact bytes verified. Local readiness evidence: `cmake-build-director/brightness2-validation/readiness.json`, `checks/prediction-replay.json`, `checks/verification.json`. Real mpv fixture checks covered full-loop gating, seek/speed bypass rejection, pause-preserving switching, saved verdicts and actual GPU UI. Prospective scoring remains behind the all-terminal barrier and rating-byte/code freeze. No human study labels were generated by preparation.

**Brightness2 review complete and analysed once.** 33/33 terminal (14 usable, 15 reject, 3 uncertain, 1 skipped). Locked status **INCONCLUSIVE**: observed screen passed (macro log-loss −0.061, Brier −0.042, 4/6 titles improved; Arrival and Revenant worse; Sicario's improvement rests on one definite candidate), but unknown-verdict bounds [−0.056, +0.043] cross zero, mainly Sicario's three uncertain candidates. Descriptively, budget 1.1/AMP 700 was rejected in 11 of 12 shots, while 1.6/1500 was usable in 10 with no rejects; model top choices were never rejected, but a fixed brightest-cell rule would match that on this panel. Results in `G:/state-aware/brightness2/key/results.json` and the protocol doc. No deployment, refit or default change is authorized; any next step needs explicit Y/N.

**Brightness3 complete; frozen rule INCONCLUSIVE.** 36/36 terminal (13 usable, 17 reject, 6 skipped: all of w09 and w10). Per shot, current 1.1/700: 1 usable / 9 reject; 1.35/1100: 4 / 6; 1.6/1500: 8 / 2 (w01 Mitty and w11 Lord of War, both bright-stratum, where 1.1/700 or 1.35/1100 was usable). The candidate fails ≤1 reject and the worst-case check. The user's pre-unsealing note (`G:/state-aware/brightness3/user-skip-note.json`: treat fully skipped shots as brighter-usable) gives 10/2 and does not change the outcome. Dark stratum: candidate 5/5 usable, current 0/5. No default change made.

**Brightness4 step 1: source brightness does not predict overshoot; step 2 not started.** Across 36 rated shots, 1.6/1500 was 26 usable / 3 reject. The three overshoots (b06, w11, w01) sit mid-distribution on mean luma, p99, near-white and ≥0.7 fractions; any threshold removing them also dims 12–20 usable shots, and the brightest shots were all usable. See `docs/research/brightness4-scene-rule-step1.md`. Open user decision: whether to adopt fixed 1.6/1500 (usable 26/29 definite vs 1/36 for 1.1/700).

**Display-peak control added.** `--display-peak N` (default 1000, 203 < N ≤ 10000) on stream/chain/GPU/observer/probe replaces the fixed 1000-nit ceiling in all generators and sets the GPU HDR10 mastering peak. Default output is byte-identical to the retained pre-change binaries (formation outputs specialized at 1000). Higher peaks verified numerically only (texture max 1130 nit at 2000, 1644 at 4000; never above the peak). Higher masters must raise AMP_MAX too. See `docs/research/results-display-peak.md`.

**Native defaults now budget 1.6 / AMP_MAX 1500** (user approved). Stream/chain/GPU/observer/probe defaults changed; explicit 1.1/700 remains byte-identical to the pre-change binaries, and the new GPU default equals the pre-change binary run at 1.6/1500. Python research tools keep implicit 1.1/700 for session-key compatibility. Known risk: ~1 in 10 shots overshoot (b06, w11, w01); `--budget-factor 1.1` restores the old look.

**Overshoot cause check: no consistent mechanism.** Render-level region measurements show the three 1.6/1500 rejects were brightened less than many usable shots (mean uplift 1.02/1.05/1.25 vs usable median 1.07, up to 1.47); skin, mid-tone and highlight uplift fall inside the usable range. b06's rejected and accepted renders are near-identical (mean ratio 1.000). Read as judgment variability; no targeted fix. See `docs/research/brightness4-overshoot-cause.md`. Suggested next: long-form viewing on the new defaults.

**Overnight checks (Loupe layers).** Visibility (ColorVideoVDP, assumed 55-inch 1000-nit at 2 m): uncertain/skipped pairs score ≥9.83 JOD, so ties are detectable; rejected and accepted brightness changes have the same magnitude (about 9.4–9.5), so visibility gives no direction (`docs/research/loupe-visibility-cvvdp.md`). Faithfulness: brightness settings leave hue and saturation unchanged (Δ median 0.00°); LOOK raises saturation about 20–30%; skin hue rotates up to about +10° toward yellow on some dark shots (b12, w02); v10's user note (face oversaturated, hand green-ish) is the only explicit colour complaint (`docs/research/loupe-colour-faithfulness.md`). Long-form excerpts ready in `G:/state-aware/longform/`; `state_aware_gpu` now skips corrupt source packets (the Mitty rip has zeroed regions; source hash still matches).

**Loupe lint v2 (calibrated).** Face-gated skin mask cut skin-hue fires 18→2 and chroma 5→0; the two survivors (v10, w02) are real faces, and v10 matches the user's only skin complaint. Banding count dropped as a gate: w01's maxed count is diffuse grain-removal speckle on the visibility map, no step contours. Pumping rule dropped pending a real cut detector: all five rated fires were missed cuts, a subtitle, or a moving bright edge element, not adaptation. Surviving candidates: v10 skin shift (human-corroborated), w01/b10 new clipping (0.2% near peak, visibility unconfirmed), grain removal (real but ~9.6–9.8 JOD). See `docs/research/loupe-lint-v2.md`. No threshold baked from an unverified count; no fix applied.

**v10 hue attributed: intended LOOK vividness, not a defect.** Five native variants at fixed brightness show the skin hue tail (p95 ≈ 10° Oklab / 11.6° ICtCp, chroma ×1.25) is unchanged by removing detail, path-to-white or the v4 fixes, and collapses to ≈1° at unit chroma request (LOOK 1.0). Median hue ≈ 0; the "green-ish hand" is the high-chroma tail of the designed +25% saturation on warm skin. No converter change warranted; a skin-aware chroma cap would be a taste decision. See `docs/research/loupe-v10-hue-attribution.md`.

**Skin-LOOK rolloff prototyped (offline).** Face-anchored YuNet skin weight modulates the chroma request: out = look1 + (1−α·w)(candidate−look1). Native sweep on v10/w02/b07/v01: skin hue tail v10 11.8°→2.5°, w02 13.4°→6.9° as α 0→1; off-skin chroma flat at full boost; no near-neutral collapse. α≈0.5 halves v10's tail while keeping a 1.12× skin boost. Trade-off is the skin saturation itself; choice is taste. Emulation only, no native change. See `docs/research/loupe-skin-look-sweep.md`, graphs in `cmake-build-director/loupe-skinlook/`.

**Per-shot adaptive skin-LOOK (offline).** Gate rolloff by measured hue tail: shots with tail ≤5° get α=0 (full boost), ≥12° get α=1, linear between. Results: v10 (tail 11°, α=0.86) drops to 3.2° with 1.05× skin boost; w02 (13°, α=1.0) to 6.9°; b07/v01 (tails <2°, α=0) keep full 1.25× boost. Adaptive beats fixed α=0.5 on every shot — better correction where needed, no penalty where clean. Off-skin chroma always preserved. See `docs/research/loupe-skin-look-adaptive.md`, crops `*.adaptive.png`.

Protocol: [brightness1-protocol.md](docs/research/brightness1-protocol.md). Source plan SHA-256 `906423a514210717469c61552023d062f06322f6361ef8e983faa82b617a8bd3`; public manifest SHA-256 `41f052857395b0eb6cdef8ee649281a922510a5e6387395e6f535868614509a3`. All 12 original-source window hashes match retest1. All 48 cell/timing identities and private white logs were checked; earlier rating logs were unchanged. No human brightness1 ratings existed at handoff preparation.

Preparation verification: 23 focused regression tests, real four-cell render/dedup/resume smoke, actual mpv UI/text-entry/partial-save checks, and analysis/phase-barrier smoke passed. Evidence is under `cmake-build-director/brightness-validation/verification.json`; automated fixture rows there are NOT human ratings.

Post-handoff audit also passed: exact seed replay of all 36 trials and 39 candidate assignments, plus two opt-in real-media regressions. A future renderer-resume guard now re-decodes and checks the stored source-window hash instead of relying on size/mtime alone. No study artifacts or ratings changed; the viewer is unchanged. The old render checkpoint remains tied to its original code hash; do not rerender the ready session with the updated renderer. Audit and as-run source snapshot: `cmake-build-director/brightness-resume-audit/`.

Viewer switching now loads the destination directly at the saved timestamp before decoding, rather than loading its beginning then seeking. Pause state and full-clip looping are preserved; real mpv checks passed at 24 and 24000/1001 fps. This Lua-only change takes effect in newly opened review windows with the existing launcher; active players were not interrupted and media/rating identities did not change. A brief decode pause may remain.

The completed logs can be scored with `python tools/state_aware/brightness_analyze.py --root G:/state-aware/brightness1`; use `--progress` for counts only. Preserve the raw logs, their revision history and the frozen media. Keep structural identity, perceptual ties, usability and uncertain judgments distinct; do not rerender the rated session or mix these logs silently into old training data.


All 20 slider1 choices and 19 calib5 responses are saved. Calib5 pair19 was intentionally skipped: it is an identical control on pair01's footage. Two mistaken pre-reset slider entries remain archived under `G:/state-aware/director/invalid-ratings/` and are excluded.

The overnight comparison is complete: all five variants missed the teacher gate. **No production SD-net retraining, film relabelling or deployment was launched.** Do not rerun old `sd_net_v4_1` training as if it used these ratings or a validated new teacher.

## Current direction: runtime brightness controls

The user explicitly authorized new controls after reaffirming that the product must remain scene-aware; a fixed look is a comparison baseline, not the goal.

Implemented and verified `--budget-factor` (default 1.1): `B = factor * 203 * mean(original-source linear luminance)`. The existing AMP_MAX default remains 700; reference white 203 and the final 1000-nit linear channel ceiling are unchanged. Budget generation, both JD4 prediction passes, formation, path-to-white and projection now agree on the selected controls. Nondefault AMP_MAX no longer leaves JD4 predicting a fixed 700 endpoint.

All five native consumers and both existing render tools support the control. The stream keeps its positional arguments and accepts `--budget-factor VALUE` as a suffix without log/dump placeholders. The chain, GPU path, observer and probe also expose named `--amp-max`. Each invocation has fixed control values; no learned or per-frame policy was added.

Build and smoke completed: analytical neutral/black cases, textured budget/peak invariants, malformed-control rejection, byte-identical old/new default chain/stream/GPU output, observer metadata, real HDR10 slider/calibration rendering, normal/proof parity, and changed-setting resume/verification rejection. See [results-budget-control.md](docs/research/results-budget-control.md) for the exact commands, limitations and retained evidence under `cmake-build-director/budget-control-check/`.

Retest1 was completed separately; preserve its picks and ambiguous marks as recorded. Its slider varied LOOK, primarily colour, rather than the new budget axis. No retest media, keys or ratings were overwritten, and no new rating set was prepared by the budget-control work.

Earlier experiments and brightness2 preparation are complete. The ready session requires 33 blinded usability judgments, zero preference trials. Await the user's completed review before unsealing prospective results; do not change sealed models, code, media or mappings, and do not launch another fit or deployment.


## Latest results and verification

Read [results-overnight-loupe.md](results-overnight-loupe.md) for the complete spoiler-free comparison, both model bases, paired title-bootstrap intervals and caveats.

Selected-basis slider MAEs: baseline 0.200; PsychoV 0.195; trained context 0.195; combined 0.210; random context 0.165. Random-context linear/quadratic are numerically tied. Every variant is worse than the training-fold-only constant (0.100); fixed1.25 is 0.140. No learned-context advantage was established. This does not select a fixed shipping look or trigger another ratings round.

The scene encoder was a small VICReg-style same-shot pilot, not an exact JEPA/PRH reproduction: 649 unrated-title pairs, 60 epochs, 20,608 parameters, 123 trained and 123 random contexts. Its held-SSL matched-view retrieval was 44/63 versus random 48/63. Preprocessing caveats and partial body-dimension collapse are documented in the report.

The combined 250-iteration run failed at a numerical iteration cap, not an established process-lifecycle failure. A uniform 1,000-iteration ceiling completed all five variants (12,060 fits); the isolated failure converged at 257 iterations. The four completed controls reproduced their original full reports and model files exactly. No objective, tolerance, split, target, weight or gate relaxation occurred.

Verification: 47 focused tests and the actual CLI self-test passed; all ten saved models reproduced their training objectives exactly with full 28 A/B / 20 slider / 50 damage coverage. Corrected feature provenance re-extracted all 346 candidate vectors byte-identically. Actual export-only on temporary checkpoint copies reproduced every context vector exactly and preserved training telemetry. All experiment jobs completed.

## Latest artifacts and safe continuation

Under `cmake-build-director/overnight-v1/`:

- `ablations-converged/<variant>/`: complete `results.json`, `models.json`, `input_signature.json`, and real optimizer/validation `progress.jsonl`.
- `ablations-converged/ablation_summary.json`: all aggregate outcomes and shared-resample paired bootstrap.
- `teacher-gate.json`: explicit MISS and no-distillation decision.
- `verification.json`, `provenance-audit.json`, `convergence-evidence.json`, `source-frozen/`: parent verification and exact fitted-source snapshots.
- `encoder/`: trained/random checkpoints, context exports, report and `training_progress.jsonl` with actual SSL losses.
- `contract.json`, `encoder-data/dataset.json`, `comparison-frames.json`: frozen source identities and exclusions.
- `psychov-features.json`: immutable fitting input; its manifest digest is newline-normalized text. `psychov-features-provenance-verified.json` has identical feature bytes and corrected raw-file hash provenance.

Preserve `ablations-final/` as the earlier 250-cap evidence; its combined directory is explicitly marked `FAILED.json`. Never treat that incomplete run as a teacher artifact.

Reporting/guard/self-test repairs after fitting changed the runner's full-file hash, not its model mathematics. Existing signatures retain the as-run hashes; `source-frozen/` preserves those bytes, and the summary records reporting-code hashes separately. `--summarize` is safe; use a fresh output directory for any new fitting experiment rather than overwriting or silently relabelling these runs.

Detailed JSON/evidence can expose reviewed choices. Share only aggregate Markdown unless the user asks to unblind.


## Frozen v5 baseline artifacts

- `cmake-build-director/loupe-pixels-v5/manifest.json`: source paths, exact starts/crops, pinned decoder commands, key/rating hashes; 53 resolved A/B rows and 20 sliders.
- `features.npz`, `choice-data.json`: actual original-SDR-relative pixel features and per-render choice sets.
- `model.npz`: corrected pair-difference GP and linear BT baselines.
- `choice-models.json`: shared per-render linear/quadratic BT + top-choice Plackett–Luce fits.
- `results.json`: complete held-title predictions, counts, damage fold coverage and selection metrics. Full results are spoiler-bearing; give the user only aggregate metrics.
- `refit-progress.jsonl`: actual streamed optimizer loss/iteration events and validation progress. Finished in 1462.324 s, following 738.736 s of source preparation.
- `results-postreview-loupe.md`: methods, commands, results and parent verification.

The previous `loupe-pixels-v4` artifact is invalid (wrong SDR seek times and zero-count damage folds); preserved with `INVALIDATED.json`. Do not train from it.

## Frozen v5 baseline outcome

28 hard noncredit A/B picks. Corrected GP accuracy 0.5714 / log-loss 0.7301; linear BT 0.5000 / 0.7407; training-fold majority 0.6071 / 0.7162.

Shared-utility PL linear: accuracy 0.6071 / log-loss 0.6908; quadratic: 0.5357 / 0.7524. Slider held-title mean selected-level errors: PL linear 0.200, quadratic 0.210, fixed1.25 0.140, training-only constant 0.100. Teacher gate **MISS**. These are development cross-validation results, not a blind quality claim.

Damage evaluation really scored all 50 rows: pairwise GP/BT 0.72; PL linear 0.90 and quadratic 0.82. No selection was tuned to the damage threshold.

## Verification and progress support

16 focused numerical/data-contract tests passed. Parent independently matched every prepared source start to review keys, replayed one real feature row exactly, loaded all arrays without pickle, verified complete damage scoring and all saved model probability outputs.

`training_progress.py` streams `TRAIN run=... phase=... model=... iteration=... max_iterations=... loss=... elapsed_s=...` and writes JSONL for the existing job widget. No fake progress or sleep polling. SD-net emits real epoch/optimizer totals and online weighted MSE; two-epoch telemetry smoke passed with bit-identical weights to silent training. This smoke was not new model training.

## Next research boundary

The PsychoV and same-shot scene-context pilot is now completed and reported above. A better representation/teacher remains research, not an approved production model. Do not silently convert this result into fixed-v4 shipping, repeat a completed fit without a new experimental question, or request another ratings round merely because these models missed.

The film manifest has 354 shots, but no film `sa_features` grids. The existing SD trainer still uses the old trailer dataset. A film adapter and a valid critic-to-label bridge are prerequisites: the 17 pixel features cannot be substituted by the old ten aggregate features. Preserve title/series grouping, overlap weighting and held-out film boundaries.

The earlier v5 refit did not change native formation or model encryption. The subsequent runtime budget-control changes are described in the current-direction section above; model encryption remains unchanged.
