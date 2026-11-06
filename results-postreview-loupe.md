# Loupe post-review: corrected reference pairing and choice evaluation

This supersedes the invalid post-review cache v4: most source seeks there were incorrectly 44.56 s, damage identities were missing, and one baseline was unfilled. No scores from that cache are accepted.

## Data and supervision

61 recorded A/B responses; 53 paired records resolved; 49 primary noncredit records (28 hard, 5 weak, 16 ties). 20 independent slider records before overlap down-weighting; 4 endpoint choices.

Controls, ambiguous observations and the archived hotkey-reset answers are excluded. Credits identified by the reviewer remain in the raw record but not primary training or scoring. An endpoint means best among the seven offered levels, not an optimum beyond the offered range. No rankings among unchosen levels or distance-based margins are invented. The pairwise baseline splits one slider choice equally over six comparisons; the PL model uses one seven-way choice. Overlapping slider windows split one scene's weight. Room metadata is not a feature.

Each render uses 3 sampled frames, 640 pixels wide, with the original SDR reference, exact source start and crop. SDR uses gamma 2.4 and BT.709→BT.2020; HDR uses ST 2084 and BT.2020. These are sampled image features, not full-video temporal certification. All raw title identities are retained and regrouped consistently across trailers, films and series. Distinct Matrix and Dune films are separate title groups; franchise correlation remains a limitation.

## Nested held-title A/B results

28 hard primary decisions across 17 title groups. Training, scaling and inner hyperparameter selection exclude the outer title, including its damage examples. Exactly 0.5 predictions receive half credit, not an automatic A win.

| Model | Hard decisions | Accuracy | Log-loss |
|---|---:|---:|---:|
| gp | 28 | 0.5714 | 0.7301 |
| linear | 28 | 0.5000 | 0.7407 |
| majority | 28 | 0.6071 | 0.7162 |

Pairwise candidate selected for A/B: **gp**. Selection uses these OOF scores; a separate blind validation is still required. Parameter choices: `{"gp": {"sigma": 2.0, "sv": 0.25}, "linear": {"l2": 10.0}}`.

The fixed-look A/B heuristic is scoped to new calib5 hard noncredit comparisons, not old rounds that helped choose 1.25. It has no calibrated probability or log-loss: n=11, accuracy=0.4545.

### Reliability of selected pairwise candidate

| Probability bin | n | Mean p(B) | Observed B rate |
|---|---:|---:|---:|
| 0.2–0.4 | 3 | 0.301 | 1.000 |
| 0.4–0.6 | 24 | 0.503 | 0.542 |
| 0.6–0.8 | 1 | 0.709 | 1.000 |

## Held-title slider selection

Pairwise models rank candidates by their mean predicted win probability against the six real alternatives. They no longer compare against a synthetic average image. Errors measure distance to the selected offered level, not to an inferred continuous optimum. The fitted constant minimises training-only weighted absolute error. Fixed 1.25 is a numeric policy baseline, not one of the seven selectable levels.

| Pairwise model | Mean selected-level error | Fixed 1.25 error | Training-only constant error | Mean rank error |
|---|---:|---:|---:|---:|
| gp | 0.2350 | 0.1400 | 0.1000 | 2.7500 |
| linear | 0.2350 | 0.1400 | 0.1000 | 2.6500 |

## Shared-utility Bradley–Terry / Plackett–Luce comparison

shared per-render utility; two-choice BT plus seven-way PL first choice; no loser order or distance margins. Linear utility and elementwise-quadratic utility use the same visual feature vector. Quadratic utility can represent an interior optimum; an odd function of feature differences generally cannot do so when changes along the look axis are approximately linear. Inner selection uses inner title-macro mean NLL/log(number of choices), scored on hard pairs and sliders. The optional nonlinear GP remains a pairwise baseline, not a scalar utility model.

| Choice model | Hard A/B accuracy | Hard A/B log-loss | Slider mean error | Slider title-mean error | Choice NLL | Prior NLL |
|---|---:|---:|---:|---:|---:|---:|
| pl_linear | 0.6071 | 0.6908 | 0.2000 | 0.2000 | 1.8549 | 1.9106 |
| pl_quadratic | 0.5357 | 0.7524 | 0.2100 | 0.2100 | 1.8127 | 1.9106 |

Best choice candidate: **pl_linear**. Teacher gate: **MISS** against the best fixed/training-only constant title-mean error 0.1000. candidate selected on these OOF results; independent blind validation still required. Uniform seven-way NLL is ln(7), about 1.946. The prior uses training-title slider counts only. No validation mappings are printed in live progress.

## Damage evaluation

Leave one named damage type/magnitude out, not an entire defect family or unseen source title. Real-pixel damage uses the original SDR as reference. No-op damages are explicitly skipped. Every feature row must belong to exactly one scored damage fold; absent folds cannot produce a PASS.

| Type | Scored rows | GP accuracy | Linear accuracy |
|---|---:|---:|---:|
| skin_hue_2deg | 2 | 1.0000 | 1.0000 |
| skin_hue_5deg | 2 | 1.0000 | 1.0000 |
| skin_hue_10deg | 2 | 1.0000 | 1.0000 |
| black_lift_0.2nit | 10 | 1.0000 | 1.0000 |
| black_lift_0.5nit | 10 | 1.0000 | 1.0000 |
| black_lift_1nit | 10 | 1.0000 | 1.0000 |
| white_tint | 4 | 0.0000 | 0.0000 |
| clip | 10 | 0.0000 | 0.0000 |

Selected pairwise model: 0.7200 over 50 scored rows; coverage plus ≥0.9 gate: **MISS**. No damage target is used to select hyperparameters.

## Reproducibility and live progress

Cache: `C:\converter-project\halide-onnx-scene-director\cmake-build-director\loupe-pixels-v5`; source manifest schema 4. `manifest.json` records every source seek/crop/decoder command and rating/key fingerprints; `results.json` contains the full census and predictions. `features.npz` uses numeric/string arrays only and loads with allow_pickle=False. The original v0 report is historical, not a result of this refit.

`progress.jsonl` mirrors the live job output: phase, completed/total folds, accepted optimizer iteration, iteration limit, objective loss and elapsed time. Loupe iterations are not SD-net epochs. No fictional ETA or withheld clip identities are emitted.

Numerical checks: PQ anchors/round-trip; ICtCp masked +5deg hue; pixel defect responses; soft/margin probit and BT finite-difference gradients/curvatures; GP/BT sign, swap symmetry, zero-difference, MAP stationarity and posterior variance; censored slider constraints and positive-margin separation checks passed.

Ratings SHA256: `a6956553c5f20800c34647eee51513245d13faab2756ff76144601a8177ce828`. Slider SHA256: `19136dfd94e137e0e4de67ba30b8260796777110815cc6fedb0a36ccf580f4ca`.

## Record dispositions

| Line | Pair | Source start | Disposition | Credit | Reason |
|---:|---|---:|---|---|---|
| 1 | review/barbie_full44 | 44.56 | kept | False | exact key/source start/crop and original SDR decoded |
| 2 | calib/sv_look | 12.88 | kept | False | exact key/source start/crop and original SDR decoded |
| 3 | calib/noc_look | 9.05 | kept | False | exact key/source start/crop and original SDR decoded |
| 4 | calib/cat_look | 0.5 | kept | False | exact key/source start/crop and original SDR decoded |
| 5 | calib/hg_look | 0.5 | kept | False | exact key/source start/crop and original SDR decoded |
| 6 | calib/dune_det | 83.33 | kept | False | exact key/source start/crop and original SDR decoded |
| 7 | calib/qp_det | 41.08 | kept | False | exact key/source start/crop and original SDR decoded |
| 8 | calib/sv_det | 77.75 | kept | False | exact key/source start/crop and original SDR decoded |
| 9 | calib/qp_ctl | None | excluded | False | identical A/B settings: control |
| 10 | calib2/pair01 | 12.88 | kept | False | exact key/source start/crop and original SDR decoded |
| 11 | calib2/pair02 | 17.27 | excluded | False | no explicit directional preference |
| 12 | calib2/pair03 | 77.75 | kept | False | exact key/source start/crop and original SDR decoded |
| 13 | calib2/pair04 | 9.05 | kept | False | exact key/source start/crop and original SDR decoded |
| 14 | calib2/pair05 | 12.8 | kept | False | exact key/source start/crop and original SDR decoded |
| 15 | calib2/pair06 | 74.16 | kept | False | exact key/source start/crop and original SDR decoded |
| 16 | calib2/pair07 | 83.33 | kept | False | exact key/source start/crop and original SDR decoded |
| 17 | calib2/pair08 | 19.64 | excluded | False | identical A/B settings: control |
| 18 | calib3/pair01 | 63.92 | kept | False | exact key/source start/crop and original SDR decoded |
| 19 | calib3/pair02 | 42.46 | kept | False | exact key/source start/crop and original SDR decoded |
| 20 | calib3/pair03 | 102.83 | kept | False | exact key/source start/crop and original SDR decoded |
| 21 | calib3/pair04 | 75.28 | kept | False | exact key/source start/crop and original SDR decoded |
| 22 | calib3/pair05 | 80.5 | excluded | False | no explicit directional preference |
| 23 | calib3/pair06 | 33.0 | kept | False | exact key/source start/crop and original SDR decoded |
| 24 | calib3/pair07 | 26.5 | kept | False | exact key/source start/crop and original SDR decoded |
| 25 | calib3/pair08 | 39.08 | kept | False | exact key/source start/crop and original SDR decoded |
| 26 | calib3/pair09 | 19.52 | kept | False | exact key/source start/crop and original SDR decoded |
| 27 | calib3/pair10 | 71.03 | kept | False | exact key/source start/crop and original SDR decoded |
| 28 | calib3/pair11 | 33.5 | kept | False | exact key/source start/crop and original SDR decoded |
| 29 | calib3/pair12 | 10.0 | excluded | False | identical A/B settings: control |
| 30 | v4review2/pair01 | 12.88 | kept | False | exact key/source start/crop and original SDR decoded |
| 31 | v4review2/pair02 | 102.83 | kept | False | exact key/source start/crop and original SDR decoded |
| 32 | v4review2/pair03 | 80.5 | kept | False | exact key/source start/crop and original SDR decoded |
| 33 | v4review2/pair04 | 17.27 | kept | False | exact key/source start/crop and original SDR decoded |
| 34 | v4review2/pair05 | 71.03 | kept | False | exact key/source start/crop and original SDR decoded |
| 35 | v4review2/pair06 | 75.28 | kept | False | exact key/source start/crop and original SDR decoded |
| 36 | v4review2/pair07 | 12.88 | excluded | False | no explicit directional preference |
| 37 | v4review2/pair08 | 102.83 | excluded | False | no explicit directional preference |
| 38 | v4review2/pair09 | 80.5 | kept | False | exact key/source start/crop and original SDR decoded |
| 39 | v4review2/pair10 | 17.27 | kept | False | exact key/source start/crop and original SDR decoded |
| 40 | v4review2/pair11 | 71.03 | kept | False | exact key/source start/crop and original SDR decoded |
| 41 | v4review2/pair12 | 75.28 | kept | False | exact key/source start/crop and original SDR decoded |
| 42 | v4review2/pair13 | 71.03 | excluded | False | identical A/B settings: control |
| 43 | calib5/pair01 | 5692.579 | kept | False | exact key/source start/crop and original SDR decoded |
| 44 | calib5/pair02 | 1056.228 | kept | False | exact key/source start/crop and original SDR decoded |
| 45 | calib5/pair03 | 6584.747 | kept | False | exact key/source start/crop and original SDR decoded |
| 46 | calib5/pair04 | 5799.094 | kept | True | exact key/source start/crop and original SDR decoded |
| 47 | calib5/pair05 | 5063.111 | kept | False | exact key/source start/crop and original SDR decoded |
| 48 | calib5/pair06 | 5352.765 | kept | False | exact key/source start/crop and original SDR decoded |
| 49 | calib5/pair07 | 109.782 | kept | False | exact key/source start/crop and original SDR decoded |
| 50 | calib5/pair08 | 672.405 | kept | False | exact key/source start/crop and original SDR decoded |
| 51 | calib5/pair09 | 171.553 | kept | False | exact key/source start/crop and original SDR decoded |
| 52 | calib5/pair10 | 3113.415 | kept | False | exact key/source start/crop and original SDR decoded |
| 53 | calib5/pair11 | 7915.38 | kept | True | exact key/source start/crop and original SDR decoded |
| 54 | calib5/pair12 | 1008.379 | kept | False | exact key/source start/crop and original SDR decoded |
| 55 | calib5/pair13 | 3768.329 | kept | False | exact key/source start/crop and original SDR decoded |
| 56 | calib5/pair14 | 6477.646 | kept | False | exact key/source start/crop and original SDR decoded |
| 57 | calib5/pair15 | 8018.03 | kept | True | exact key/source start/crop and original SDR decoded |
| 58 | calib5/pair16 | 3046.617 | kept | False | exact key/source start/crop and original SDR decoded |
| 59 | calib5/pair17 | 5085.744 | kept | False | exact key/source start/crop and original SDR decoded |
| 60 | calib5/pair18 | 6990.529 | kept | True | exact key/source start/crop and original SDR decoded |
| 61 | calib5/pair20 | 2714.571 | kept | False | exact key/source start/crop and original SDR decoded |

## Limits

Small, correlated dataset from one observer. These are cross-validation comparisons used for development, not a fresh blind quality win. Source masks and three sampled frames can miss localized/temporal defects. The 17 pixel features are not interchangeable with the old ten aggregate features. No full film relabelling or SD training is certified by this report.

## Executed commands and parent verification

From the scene-director worktree:

```text
C:/Users/samha/AppData/Local/Programs/Python/Python313/python.exe -u -B tools/state_aware/loupe.py --prepare-only --cache cmake-build-director/loupe-pixels-v5 --reuse-cache cmake-build-director/loupe-pixels-v3 --reuse-cache cmake-build-director/loupe-pixels-v4 --ffmpeg C:/converter-project/halide-onnx-scene-director/cmake-build-director/_deps/ffmpegsdk-src/bin/ffmpeg.exe --ffprobe C:/converter-project/halide-onnx-scene-director/cmake-build-director/_deps/ffmpegsdk-src/bin/ffprobe.exe
C:/Users/samha/AppData/Local/Programs/Python/Python313/python.exe -u -B tools/state_aware/loupe.py --offline --cache cmake-build-director/loupe-pixels-v5 --progress-log cmake-build-director/loupe-pixels-v5/refit-progress.jsonl --report results-postreview-loupe.md
C:/Users/samha/AppData/Local/Programs/Python/Python313/python.exe -B -m unittest discover -s tools/state_aware -p "test_loupe_*.py"
```

- Preparation: 738.736 s; all 53 resolved pairs and 20 sliders completed.
- Feature extraction, nested fits and evaluation: 1462.324 s.
- Final accepted optimizer iterations: GP 5, pairwise BT 6, linear-utility PL 14, quadratic-utility PL 12. Limits were 100 and 250 respectively; convergence stopped them earlier. These are not SD-net epochs.
- All 16 regression tests passed. Parent independently checked all source starts against keys, loaded all NPZ arrays without pickle, replayed one real source/render feature difference exactly, verified all 50 damage rows are assigned/scored, loaded both frozen pairwise models, and normalized every saved choice-model prediction.
- SD-net telemetry was smoke-exercised for two actual optimizer epochs on an existing feature fixture. Logged and silent runs produced identical weights; epoch/iteration totals and finite losses were checked. This was a telemetry smoke, not a new production SD-net training run.
- Future SD runs emit each epoch's online weighted MSE in normalized output units, optimizer step/total, epoch/total and elapsed time. Held-out evaluation appears once after training; it is not used as an epoch-selection signal.

The earlier `loupe-pixels-v4` cache is preserved with `INVALIDATED.json`; never use it for teacher labels. The current PL teacher gate is a MISS, so no film relabelling or SD-net distillation was launched.
