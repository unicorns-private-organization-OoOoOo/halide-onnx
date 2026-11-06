# Overnight PsychoV and scene-context comparison

## Decision

All five complete variants missed the frozen teacher gate. **No production SD-net training, film relabelling, or model deployment was started.** This result does not select a fixed shipping look and does not trigger another ratings round.

## Frozen comparison

- Same corrected `loupe-pixels-v5` inputs: 53 A/B decisions, 20 seven-level sliders and 50 synthetic damage decisions; 123 decisions / 346 candidate renders. No ratings, targets, weights or candidate order changed.
- Scoring: 28 hard noncredit A/B choices; 20 sliders over 10 title groups; 21 scored title groups across human decisions. All 50 damage rows were scored under eight leave-one-damage-group-out folds for each model.
- Shared-utility linear and elementwise-quadratic BT/top-choice Plackett–Luce models. Same nested title validation, training-only standardization, L2 grid `(0.01, 0.1, 1.0)`, zero initialization and tolerances `gtol=1e-8`, `ftol=1e-12`.
- Every variant was recomputed under the same 1,000-iteration ceiling: 2,412 successful fits per variant, 12,060 total. CPU BLAS was limited to one thread per fit process.
- Teacher gate: selected-level title-macro MAE must be strictly below the strongest frozen control. Basis selection uses these same OOF results; this remains development evaluation, not independent blind validation.

### Controls

| Slider control | Held-title MAE |
|---|---:|
| Training-fold-only constant | 0.100 |
| Fixed 1.2 | 0.120 |
| Fixed 1.25 | 0.140 |
| Fixed 1.3 | 0.160 |

### All model outcomes

Lower log-loss and slider MAE are better. A/B and damage columns are accuracies. Every row has 28 A/B, 20 slider and 50 damage observations.

| Features | Columns | Basis | A/B | A/B log-loss | Slider MAE | Slider NLL | Damage |
|---|---:|---|---:|---:|---:|---:|---:|
| Baseline | 17 | linear | 0.607 | 0.691 | 0.200 | 1.855 | 0.90 |
| Baseline | 17 | quadratic | 0.536 | 0.752 | 0.210 | 1.813 | 0.82 |
| + PsychoV | 49 | linear | 0.679 | 0.676 | 0.195 | 1.844 | 0.80 |
| + PsychoV | 49 | quadratic | 0.607 | 0.744 | 0.205 | 2.242 | 0.82 |
| + trained scene context | 33 | linear | 0.500 | 0.697 | 0.220 | 2.033 | 0.94 |
| + trained scene context | 33 | quadratic | 0.571 | 0.859 | 0.195 | 1.945 | 0.82 |
| + PsychoV + trained context | 65 | linear | 0.607 | 0.708 | 0.220 | 2.038 | 0.80 |
| + PsychoV + trained context | 65 | quadratic | 0.571 | 0.797 | 0.210 | 1.931 | 0.82 |
| + random scene context | 33 | linear | 0.679 | 0.648 | 0.165 | 1.847 | 0.90 |
| + random scene context | 33 | quadratic | 0.714 | 1.029 | 0.165 | 1.875 | 0.84 |

Random-context linear/quadratic slider MAEs differ only by floating-point noise (~3e-17): treat them as tied. The stored `selected_model` names quadratic; that is not evidence that quadratic is better. No variant passed the gate.

### Paired uncertainty

2,000 paired title-group bootstrap resamples, seed 20261021, with one shared index matrix across every contrast. The table uses observed differences, not the bootstrap-average estimate. Negative differences favour the first method. These intervals are descriptive: only ten slider titles, and basis/variant selection used the same OOF results.

| Selected variant | MAE difference vs baseline | 95% interval | Difference vs training-only constant | 95% interval |
|---|---:|---|---:|---|
| Baseline | +0.000 | — | +0.100 | [+0.030, +0.200] |
| + PsychoV | -0.005 | [-0.045, +0.030] | +0.095 | [+0.025, +0.195] |
| + trained scene context | -0.005 | [-0.055, +0.045] | +0.095 | [+0.010, +0.200] |
| + PsychoV + trained context | +0.010 | [-0.065, +0.095] | +0.110 | [+0.010, +0.225] |
| + random scene context | -0.035 | [-0.095, +0.025] | +0.065 | [+0.020, +0.115] |

Trained-minus-random context MAE difference: +0.030, descriptive 95% interval [-0.035, +0.105]. No learned-context advantage was established. The PsychoV improvement over baseline also spans zero.

## Scene encoder and diagnostic scope

- A small **VICReg-style same-shot pilot**, not an exact JEPA/PRH/LeJEPA reproduction and not evidence for a claimed label-efficiency multiplier.
- 649 correlated same-shot pairs from ten unrated training titles: 586 SSL-training / 63 SSL-validation pairs. All 26 reviewed title groups and declared validation/test exclusions were excluded. Parent verified all 1,298 cached image hashes and all 123 original-SDR source identities.
- 20,608 parameters; 60 epochs / 1,140 optimizer steps; fixed final-epoch checkpoint, never selected using human performance. Reported training elapsed time 98.1 s and peak PyTorch allocated VRAM 0.066 GB.
- 32D body descriptors projected to 8D with PCA fitted only on SSL-training images. Both trained and matched random checkpoints export the same 123 original-SDR contexts. Only candidate-varying context × colourfulness/skin-colourfulness interactions enter the choice model; source-only context is not appended.
- Held-SSL-validation matched-view retrieval: trained 44/63 (69.8%), random 48/63 (76.2%). This is within pretraining titles, not held-out human preference accuracy. Some 32D body coordinates are dead ReLUs; the reported singular-value rank uses a 1%-of-largest cutoff, not entropy effective rank.
- PsychoV adds 16 values and 16 availability columns. In these artifacts, availability is candidate-constant and cancels in the utility comparison. Overflow measurements are rarely active; scene-normalized diagnostics often resemble the D65 diagnostics. These are source-relative diagnostics, not an exact A2 gamut projection or a complete appearance model.
- Pretraining uses Pillow high-byte conversion of 16-bit RGB PNGs; rated-source export rounds uint16/257. They differ by at most one 8-bit code, and upstream resize paths differ (1920→160 versus 640→160). Common final geometry does not make the upstream preprocessing identical. No post-result preprocessing change was made.
- Synthetic damage detection is not independent evidence of subjective visual quality. See [feature design](docs/research/results-psychov-feature-design.md), [data preparation](results-overnight-data.md) and [encoder report](results-scene-encoder-overnight.md).

## Numerical failure and rerun policy

The original combined run failed during an inner quadratic damage-validation fit at the 250-iteration cap. Earlier process-lifecycle explanations were not established. The exact failing fit and both solver outcomes are retained in `overnight-v1/convergence-evidence.json`; the incomplete directory has `FAILED.json`.

Astra reviewed the strongly convex, positively regularized objective. The sole fitting-policy change was a uniform ceiling of 1,000 iterations, fixed using numerical convergence evidence rather than validation scores. The isolated fit converged at iteration 257 by the unchanged relative-objective stopping criterion; its infinity-norm gradient was about 6.23e-6, so this is not a claim that the gradient tolerance was met.

All five variants were recomputed from scratch. The four previously completed controls have **exactly identical saved reports** (including grids, selections and predictions) and **exactly identical final coefficients/scalers** to their 250-cap artifacts. No tolerances, feature values, hyperparameter grids, splits, labels, weights or gate thresholds were relaxed.

## Verification and reporting repairs

- 47 focused tests passed; the real ablation `--self-test` and data-tool CLI entrypoint passed. Copied-algorithm and source-text tests were replaced with tests of production preprocessing, leakage guards and report preservation.
- All ten final models were reloaded. Their complete training objectives reproduced exactly; probabilities were finite and normalized for all 123 decisions. Parent independently checked scored IDs, 21 folds, 28 A/B / 20 slider / 50 damage coverage, and reported accuracy/MAE calculations.
- The paired-bootstrap variant-order bug was reproduced with a failing regression test, then fixed by sharing one resample matrix. All variants now have fixed-1.25 and training-constant contrasts. Context roles and title-group consistency are checked before publishing those comparisons.
- The original PsychoV manifest digest was a newline-normalized text hash, not a byte hash. It remains preserved as-run. Corrected extraction to a separate artifact verified the raw manifest digest and reproduced all 346 × 32 feature values bit-for-bit. The redundant always-null diagnostic was removed.
- Actual GPU `--export-only` was exercised on temporary copies of both checkpoints and the report: all 123 trained and 123 random context vectors reproduced exactly, while original training time, memory, configuration and environment survived. Temporary smoke artifacts were removed; frozen inputs were not overwritten.
- Fitted-source snapshots are byte-verified under `source-frozen/`. Later runner changes affect reporting/guards/self-test only; `ablation_summary.json` records the reporting-code hashes separately. New experiments need a fresh output directory; strict signature matching intentionally refuses to silently relabel old runs.
- Extraction emitted expected empty-slice warnings for unavailable frame statistics; final vectors remained finite with explicit availability flags. No warning suppression or invented measurements were added.

## Artifacts and continuation

All paths below are under `cmake-build-director/overnight-v1/`:

- `ablations-converged/<variant>/{results.json,models.json,input_signature.json,progress.jsonl}`: complete uniform-budget comparisons. Each log contains real optimizer loss/iterations and validation progress.
- `ablations-converged/ablation_summary.json`: aggregate outcomes and paired bootstrap.
- `teacher-gate.json`: explicit MISS / no-distillation decision.
- `verification.json`, `provenance-audit.json`, `convergence-evidence.json`, `source-frozen/`: verification and exact-run provenance.
- `encoder/{trained.pt,init_random.pt,trained_context.json,random_context.json,report.json,training_progress.jsonl}`: learned/random checkpoints, exported contexts and real SSL loss history.
- `psychov-features.json`: immutable fitting input. `psychov-features-provenance-verified.json`: numerically identical extraction with corrected byte-hash provenance.
- `contract.json`, `encoder-data/dataset.json`, `comparison-frames.json`: frozen data identities.

Only aggregate results are presented here. Detailed result/evidence files may expose reviewed choices; keep them out of a blind review transcript.

No native formation or model-encryption code changed. Read `RESUME.md` before continuing. The next research decision is about a better representation/teacher, not automatic distillation of a failed judge, automatic fixed-look shipping, or an automatic request for more ratings.
