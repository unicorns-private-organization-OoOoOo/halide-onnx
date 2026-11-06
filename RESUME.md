# Resume: completed ratings, corrected Loupe/PL refit

## Current stop point

All 20 slider1 choices and 19 calib5 responses are saved. Calib5 pair19 was intentionally skipped: it is an identical control on pair01's footage. Two mistaken pre-reset slider entries remain archived under `G:/state-aware/director/invalid-ratings/` and are excluded.

The corrected refit completed. **No production SD-net retraining or film relabelling was launched:** the teacher failed its slider-selection gate. Do not rerun the old `sd_net_v4_1` training as if it used the newly completed ratings.

## Valid artifacts

- `cmake-build-director/loupe-pixels-v5/manifest.json`: source paths, exact starts/crops, pinned decoder commands, key/rating hashes; 53 resolved A/B rows and 20 sliders.
- `features.npz`, `choice-data.json`: actual original-SDR-relative pixel features and per-render choice sets.
- `model.npz`: corrected pair-difference GP and linear BT baselines.
- `choice-models.json`: shared per-render linear/quadratic BT + top-choice Plackett–Luce fits.
- `results.json`: complete held-title predictions, counts, damage fold coverage and selection metrics. Full results are spoiler-bearing; give the user only aggregate metrics.
- `refit-progress.jsonl`: actual streamed optimizer loss/iteration events and validation progress. Finished in 1462.324 s, following 738.736 s of source preparation.
- `results-postreview-loupe.md`: methods, commands, results and parent verification.

The previous `loupe-pixels-v4` artifact is invalid (wrong SDR seek times and zero-count damage folds); preserved with `INVALIDATED.json`. Do not train from it.

## Outcome

28 hard noncredit A/B picks. Corrected GP accuracy 0.5714 / log-loss 0.7301; linear BT 0.5000 / 0.7407; training-fold majority 0.6071 / 0.7162.

Shared-utility PL linear: accuracy 0.6071 / log-loss 0.6908; quadratic: 0.5357 / 0.7524. Slider held-title mean selected-level errors: PL linear 0.200, quadratic 0.210, fixed1.25 0.140, training-only constant 0.100. Teacher gate **MISS**. These are development cross-validation results, not a blind quality claim.

Damage evaluation really scored all 50 rows: pairwise GP/BT 0.72; PL linear 0.90 and quadratic 0.82. No selection was tuned to the damage threshold.

## Verification and progress support

16 focused numerical/data-contract tests passed. Parent independently matched every prepared source start to review keys, replayed one real feature row exactly, loaded all arrays without pickle, verified complete damage scoring and all saved model probability outputs.

`training_progress.py` streams `TRAIN run=... phase=... model=... iteration=... max_iterations=... loss=... elapsed_s=...` and writes JSONL for the existing job widget. No fake progress or sleep polling. SD-net emits real epoch/optimizer totals and online weighted MSE; two-epoch telemetry smoke passed with bit-identical weights to silent training. This smoke was not new model training.

## Next research, already queued by the user

PsychoV-derived diagnostics and a JEPA scene-encoder ablation may address the missing visual/context information. Compare under frozen title splits and against the corrected baselines before distilling. Do not silently convert this into fixed-v4 shipping or request another ratings round merely because a model misses.

The film manifest has 354 shots, but no film `sa_features` grids. The existing SD trainer still uses the old trailer dataset. A film adapter and a valid critic-to-label bridge are prerequisites: the 17 pixel features cannot be substituted by the old ten aggregate features. Preserve title/series grouping, overlap weighting and held-out film boundaries.

No code changes to native formation or model encryption were made in this refit.
