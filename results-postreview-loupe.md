# Loupe post-review results

## Preflight (full temporal processing, sampled checks)

20 six-second shots; native **D>J>V**, ShotWhite enabled, looks 1.25 and 1.6. All 2876 frames processed in sequence; **240 sampled frames** checked. This validates the sampled outputs with full temporal state, not every output frame.

Reported maximum APL ratio **1.100000466**, maximum out-of-BT.2020 fraction **0**. Worst sampled hue p95 **9.298851547°**, pixel maximum **106.2528671°**. YuNet face instances: 75; worst sampled skin-hue p95 **1.718802833°**.

Violation list: `[]`. Tolerance example: slider01: APL 0.0001, gamut 1e-05 nit.

## Method

This run supersedes the invalid earlier v0 numbers. No damage-accuracy target was used to select parameters.

Serial CPU ffmpeg; 3 frames per file at approximately 0, 2 and 4 seconds, 640-pixel width, source crop preserved. RGB48LE is full-range **RGB**, not BGR. ffmpeg inverts BT.2020 YCbCr; numpy applies ST 2084 per channel (c2=2413/128, c3=2392/128). No arbitrary range rescale or RGB/XYZ matrix. Original SDR sources use gamma 2.4 → linear BT.709 → BT.2020, white=203 nits. One `extract_pair()` path, **17 features**: colourfulness, lightness, contrast, skin_colourfulness, skin_lightness, sky_colourfulness, sky_lightness, neutral_colourfulness, neutral_lightness, skin_hue_drift, skin_chroma, face_count, near_white_tint, black_floor, highlight_clip, sky_hue_gain, edge_gain. A/B = F(B,SDR)−F(A,SDR); y=1 means B wins. Three sampled differences are averaged per row. No 12-dimensional aggregate training path and no title-substring window matching. Exact set/clip/start keys; legacy sources follow render_calib.py's original ordered inventory lookup. Barbie start is 44.56s, from the review README, not 44.0s. All six directional v4review2 A/B render pairs actually exist and were decoded; their key-matched versions are retained, with no Barbie substitution.

Damage uses **10 slider shots**, clean **look 1.2** (authorized substitute: look_1.25.mp4 does not exist). The SDR reference is always the original source in shots.json, never a slider HDR render. Skin +2/+5/+10° rotates Ct/Cp in genuine BT.2100 ICtCp inside YuNet boxes only; absent faces are explicitly skipped. Black lifts add 0.2/0.5/1 nit. White tint adds Ct=0.01,Cp=0.005 in bright neutral source regions. Highlight clipping caps luminance at the clean frame's 95th percentile above 1 nit, preserving RGB ratios. No-op defects are skipped with reasons. Training uses F(damaged,SDR)−F(clean,SDR); direct F(damaged,clean)−F(clean,clean) is recorded separately as diagnostics. No invented masks, feature-level perturbations or substitutions for missing render versions.

GP: odd RBF + linear covariance on pair differences, amplitude shrinks both components. Soft targets use y·logΦ(f/σ)+(1−y)·logΦ(−f/σ), with weighted derivatives and symmetric Laplace solve. Prediction is Φ(μ/√(σ²+latent variance)), variance subtracts sum(V²). Noise floor σ≥1 (parent-directed correction superseding the earlier 0.1–0.5 grid), amplitude {0.25,0.5,1,2}, noise {1,2}. Linear BT has zero intercept and L2 {0.1,1,10}. Both use the same fold-local RMS scaling of training differences, without centering. Damage weight=0.5; all real rows have weight1. Only explicit A/B/v3/v4 picks are hard-scored. Weak picks ("-weak" suffix or calib5 strength=slight) use target0.7 for the chosen side; no vote is taken from A-implied; noncontrol same/nopref targets are0.5. Mixed/unclear and identical-setting controls are excluded. A/B baselines: train-fold majority B-rate plus a fixed closer-to-1.25 rule (no fitting; calib5 look rows only, others 0.5). No other fixed-look rules. User-identified credit scenes are kept raw but excluded from the primary narrative fit and evaluation; sensitivity is reported separately. Hyperparameters use inner title-held-out hard-pick log-loss, never damage accuracy; outer headline predictions are nested OOF on hard picks only. Whole film series share one fold; explicit same-film trailer/feature groups share a group; distinct sequels stay separate; overlapping JohnWick01/06 survey windows share one group. Final parameters use hard-pick LOTO, then models refit on all permitted hard/soft rows.

**Actual default: gp**, selected by nested hard-pick OOF log-loss; both GP and linear BT remain explicit load_model options. Model arrays, scale, feature names, selected default and evidence are saved locally alongside the cache. Accepted slider records: 20; log present: True. Each accepted choice contributes six chosen-versus-other-level pixel comparisons normalized to sum 1 per human choice (relative weight=|Δ|/0.1 over the choice total); overlapping slider01/06 rows halved; all slider margins 0.0. Censored1.0/1.6 endpoints provide only in-range ordinal constraints, never an exact optimum regression. These auxiliary rows follow title-held-out exclusion and never enter the hard A/B metric denominator; empty/absent logs contribute zero rows. Latest accepted record per shot is used.

## Numerical checks

PQ anchors/round-trip; ICtCp masked +5deg hue; pixel defect responses; soft/margin probit and BT finite-difference gradients/curvatures; GP/BT sign, swap symmetry, zero-difference, MAP stationarity and posterior variance; censored slider constraints and positive-margin separation checks passed.

Decoded clean slider peak range: 18.476–970.759 nits across sampled frames; peaks are not expected to equal the native preflight's different look/processing path.

## Row census

61 preference records; 29 explicit hard non-control picks (incl. credit); 28 primary hard kept, 1 hard dropped/excluded-from-primary. Training also uses 5 weak and 19 same/nopref rows, plus 120 accepted-slider constraints; these do not increase the scored denominator.

| line | set/clip | start | pick | disposition | credit | reason |
|---:|---|---:|---|---|---|---|
| 1 | review/barbie_full44 | 44.56 | B | kept | False | exact key/provenance, both renders and original SDR decoded |
| 2 | calib/sv_look | 44.56 | B | kept | False | exact key/provenance, both renders and original SDR decoded |
| 3 | calib/noc_look | 44.56 | B | kept | False | exact key/provenance, both renders and original SDR decoded |
| 4 | calib/cat_look | 44.56 | same | kept | False | exact key/provenance, both renders and original SDR decoded |
| 5 | calib/hg_look | 44.56 | B | kept | False | exact key/provenance, both renders and original SDR decoded |
| 6 | calib/dune_det | 44.56 | A | kept | False | exact key/provenance, both renders and original SDR decoded |
| 7 | calib/qp_det | 44.56 | B | kept | False | exact key/provenance, both renders and original SDR decoded |
| 8 | calib/sv_det | 44.56 | same | kept | False | exact key/provenance, both renders and original SDR decoded |
| 9 | calib/qp_ctl | None | same | excluded | False | identical A/B settings: control |
| 10 | calib2/pair01 | 44.56 | B | kept | False | exact key/provenance, both renders and original SDR decoded |
| 11 | calib2/pair02 | 17.27 | unclear | excluded | False | no explicit directional preference |
| 12 | calib2/pair03 | 44.56 | B | kept | False | exact key/provenance, both renders and original SDR decoded |
| 13 | calib2/pair04 | 44.56 | B-weak | kept | False | exact key/provenance, both renders and original SDR decoded |
| 14 | calib2/pair05 | 44.56 | B | kept | False | exact key/provenance, both renders and original SDR decoded |
| 15 | calib2/pair06 | 44.56 | same | kept | False | exact key/provenance, both renders and original SDR decoded |
| 16 | calib2/pair07 | 44.56 | same | kept | False | exact key/provenance, both renders and original SDR decoded |
| 17 | calib2/pair08 | 19.64 | same | excluded | False | identical A/B settings: control |
| 18 | calib3/pair01 | 44.56 | nopref | kept | False | exact key/provenance, both renders and original SDR decoded |
| 19 | calib3/pair02 | 44.56 | nopref | kept | False | exact key/provenance, both renders and original SDR decoded |
| 20 | calib3/pair03 | 44.56 | nopref | kept | False | exact key/provenance, both renders and original SDR decoded |
| 21 | calib3/pair04 | 44.56 | nopref | kept | False | exact key/provenance, both renders and original SDR decoded |
| 22 | calib3/pair05 | 80.5 | A-implied | excluded | False | no explicit directional preference |
| 23 | calib3/pair06 | 44.56 | nopref | kept | False | exact key/provenance, both renders and original SDR decoded |
| 24 | calib3/pair07 | 44.56 | nopref | kept | False | exact key/provenance, both renders and original SDR decoded |
| 25 | calib3/pair08 | 44.56 | nopref | kept | False | exact key/provenance, both renders and original SDR decoded |
| 26 | calib3/pair09 | 44.56 | B | kept | False | exact key/provenance, both renders and original SDR decoded |
| 27 | calib3/pair10 | 44.56 | B | kept | False | exact key/provenance, both renders and original SDR decoded |
| 28 | calib3/pair11 | 44.56 | B | kept | False | exact key/provenance, both renders and original SDR decoded |
| 29 | calib3/pair12 | 10.0 | same | excluded | False | identical A/B settings: control |
| 30 | v4review2/pair01 | 44.56 | nopref | kept | False | exact key/provenance, both renders and original SDR decoded |
| 31 | v4review2/pair02 | 44.56 | same | kept | False | exact key/provenance, both renders and original SDR decoded |
| 32 | v4review2/pair03 | 44.56 | v4 | kept | False | exact key/provenance, both renders and original SDR decoded |
| 33 | v4review2/pair04 | 44.56 | same | kept | False | exact key/provenance, both renders and original SDR decoded |
| 34 | v4review2/pair05 | 44.56 | v4 | kept | False | exact key/provenance, both renders and original SDR decoded |
| 35 | v4review2/pair06 | 44.56 | v4 | kept | False | exact key/provenance, both renders and original SDR decoded |
| 36 | v4review2/pair07 | 12.88 | mixed | excluded | False | no explicit directional preference |
| 37 | v4review2/pair08 | 102.83 | mixed | excluded | False | no explicit directional preference |
| 38 | v4review2/pair09 | 44.56 | v4-weak | kept | False | exact key/provenance, both renders and original SDR decoded |
| 39 | v4review2/pair10 | 44.56 | v3-weak | kept | False | exact key/provenance, both renders and original SDR decoded |
| 40 | v4review2/pair11 | 44.56 | v4 | kept | False | exact key/provenance, both renders and original SDR decoded |
| 41 | v4review2/pair12 | 44.56 | v4 | kept | False | exact key/provenance, both renders and original SDR decoded |
| 42 | v4review2/pair13 | 71.03 | same | excluded | False | identical A/B settings: control |
| 43 | calib5/pair01 | 44.56 | same | kept | False | exact key/provenance, both renders and original SDR decoded |
| 44 | calib5/pair02 | 44.56 | A | kept | False | exact key/provenance, both renders and original SDR decoded |
| 45 | calib5/pair03 | 44.56 | B | kept | False | exact key/provenance, both renders and original SDR decoded |
| 46 | calib5/pair04 | 44.56 | same | kept | True | exact key/provenance, both renders and original SDR decoded |
| 47 | calib5/pair05 | 44.56 | B | kept | False | exact key/provenance, both renders and original SDR decoded |
| 48 | calib5/pair06 | 44.56 | B | kept | False | exact key/provenance, both renders and original SDR decoded |
| 49 | calib5/pair07 | 44.56 | A | kept | False | exact key/provenance, both renders and original SDR decoded |
| 50 | calib5/pair08 | 44.56 | same | kept | False | exact key/provenance, both renders and original SDR decoded |
| 51 | calib5/pair09 | 44.56 | B | kept | False | exact key/provenance, both renders and original SDR decoded |
| 52 | calib5/pair10 | 44.56 | A | kept | False | exact key/provenance, both renders and original SDR decoded |
| 53 | calib5/pair11 | 44.56 | A | kept | True | exact key/provenance, both renders and original SDR decoded |
| 54 | calib5/pair12 | 44.56 | A | kept | False | exact key/provenance, both renders and original SDR decoded |
| 55 | calib5/pair13 | 44.56 | B | kept | False | exact key/provenance, both renders and original SDR decoded |
| 56 | calib5/pair14 | 44.56 | A | kept | False | exact key/provenance, both renders and original SDR decoded |
| 57 | calib5/pair15 | 44.56 | same | kept | True | exact key/provenance, both renders and original SDR decoded |
| 58 | calib5/pair16 | 44.56 | A | kept | False | exact key/provenance, both renders and original SDR decoded |
| 59 | calib5/pair17 | 44.56 | B | kept | False | exact key/provenance, both renders and original SDR decoded |
| 60 | calib5/pair18 | 44.56 | same | kept | True | exact key/provenance, both renders and original SDR decoded |
| 61 | calib5/pair20 | 44.56 | B | kept | False | exact key/provenance, both renders and original SDR decoded |

## Nested leave-one-title-out (primary: credit excluded)

n=28 primary hard picks over **17 title groups**; 52 primary hard/soft training rows (173 incl. credit, before slider constraints). Majority probabilities are the training fold's explicit hard B-pick rate; soft targets never enter its rate or scored denominator.

| model | accuracy | log-loss |
|---|---:|---:|
| gp | 0.7143 | 0.5637 |
| linear | 0.6071 | 0.7257 |
| majority | 0.3929 | 16.7760 |
| fixed125 | 0.6429 | 7.1058 |

Final parameters: `{"gp": {"sigma": 1.0, "sv": 2.0}, "linear": {"l2": 10.0}}`.

### OOF reliability (actual default, primary)

| probability bin | n | mean p(B) | observed B rate |
|---|---:|---:|---:|
| 0.0–0.2 | 1 | 0.172 | 0.000 |
| 0.2–0.4 | 2 | 0.260 | 0.000 |
| 0.4–0.6 | 18 | 0.507 | 0.611 |
| 0.6–0.8 | 6 | 0.686 | 0.833 |
| 0.8–1.0 | 1 | 0.818 | 1.000 |

### Per-hard-row OOF probabilities (primary; credit flagged)

| row | y(B) | GP | linear BT | majority | credit |
|---|---:|---:|---:|---:|---|
| review/barbie_full44 | 1 | 0.5782 | 0.5239 | 0.0000 | primary |
| calib/sv_look | 1 | 0.8184 | 0.9397 | 0.0000 | primary |
| calib/noc_look | 1 | 0.4169 | 0.5813 | 0.0000 | primary |
| calib/hg_look | 1 | 0.7014 | 0.4860 | 0.0000 | primary |
| calib/dune_det | 0 | 0.4065 | 0.4272 | 0.0000 | primary |
| calib/qp_det | 1 | 0.6538 | 0.5969 | 0.0000 | primary |
| calib2/pair01 | 1 | 0.7689 | 0.9510 | 0.0000 | primary |
| calib2/pair03 | 1 | 0.5372 | 0.0905 | 0.0000 | primary |
| calib2/pair05 | 1 | 0.4581 | 0.3215 | 0.0000 | primary |
| calib3/pair09 | 1 | 0.4546 | 0.2242 | 0.0000 | primary |
| calib3/pair10 | 1 | 0.6524 | 0.5716 | 0.0000 | primary |
| calib3/pair11 | 1 | 0.7353 | 0.5868 | 0.0000 | primary |
| v4review2/pair03 | 0 | 0.5498 | 0.6616 | 0.0000 | primary |
| v4review2/pair05 | 0 | 0.2568 | 0.3782 | 0.0000 | primary |
| v4review2/pair06 | 1 | 0.5654 | 0.4715 | 0.0000 | primary |
| v4review2/pair11 | 0 | 0.1723 | 0.3153 | 0.0000 | primary |
| v4review2/pair12 | 0 | 0.4711 | 0.6135 | 0.0000 | primary |
| calib5/pair02 | 0 | 0.5190 | 0.5098 | 0.0000 | primary |
| calib5/pair03 | 1 | 0.4819 | 0.5015 | 0.0000 | primary |
| calib5/pair05 | 1 | 0.5365 | 0.3649 | 0.0000 | primary |
| calib5/pair06 | 1 | 0.5559 | 0.5186 | 0.0000 | primary |
| calib5/pair07 | 0 | 0.4950 | 0.5022 | 0.0000 | primary |
| calib5/pair09 | 1 | 0.5272 | 0.5142 | 0.0000 | primary |
| calib5/pair10 | 0 | 0.6031 | 0.4660 | 0.0000 | primary |
| calib5/pair12 | 0 | 0.4262 | 0.4963 | 0.0000 | primary |
| calib5/pair13 | 1 | 0.5738 | 0.5331 | 0.0000 | primary |
| calib5/pair14 | 0 | 0.5710 | 0.5044 | 0.0000 | primary |
| calib5/pair16 | 0 | 0.2627 | 0.3193 | 0.0000 | primary |
| calib5/pair11 | 0 | 0.7982 | 0.6192 | 0.0000 | CREDIT-excluded |

## Damage leave-one-type-out

50 shot/type rows; every shot of the named held-out type is excluded together, including preprocessing. The three hue magnitudes and three lift magnitudes are separate types; this is not leave-one-defect-family-out. Each fold selects parameters by hard-pick LOTO using only the remaining damage types. Clean preferred iff p(damaged>clean)<0.5; ties count as failures.

| type | n | GP accuracy | linear BT accuracy |
|---|---:|---:|---:|
| skin_hue_2deg | 0 | None | None |
| skin_hue_5deg | 0 | None | None |
| skin_hue_10deg | 0 | None | None |
| black_lift_0.2nit | 0 | None | None |
| black_lift_0.5nit | 0 | None | None |
| black_lift_1nit | 0 | None | None |
| white_tint | 0 | None | None |
| clip | 0 | None | None |

Overall GP **1.0000**; linear BT **1.0000**. Actual-default target ≥0.9: **PASS**. No target-driven selection or label flipping.

Skipped frame/defect combinations: 97; reasons: no YuNet face boxes; no invented face mask (78); no bright neutral source pixels (19).

## Per-defect contributions

Final-fit absolute linear logit contributions (or nonadditive GP group-ablation effects), normalized within each row set. These are learned model contributions, not causal certification and not forced to match the injected type.

| evaluated rows | skin | black_floor | white_tint | clip | gamut_sky | detail_tone |
|---|---:|---:|---:|---:|---:|---:|
| hard A/B | 0.1099 | 0.0042 | 0.4085 | 0.0000 | 0.4272 | 0.0501 |
| all damage | 0.0861 | 0.1203 | 0.1762 | 0.1105 | 0.0886 | 0.4184 |

Direct damage diagnostics (same clean frame reference; no fabricated response):

| type | skin hue p95 delta (deg) | black floor delta (nit) | white tint delta (ICtCp) | clip fraction delta |
|---|---:|---:|---:|---:|

## Limits

Tiny preference sample; B-side imbalance; one-frame-reference masks per sampled frame; downscaled spatial evidence, not temporal quality or banding certification. Damage LODO tests unseen magnitudes/types on already represented source shots, not unseen titles. Test-set metric improvements are not guaranteed; the measured result above is authoritative.

## Slider whole-title-out evaluation (default-model OOF; censor-aware)

Mean rank error **1.800** ranks; mean selected-level error **0.160** look units; fixed-1.25 mean selected-level error **0.140**; train-fold best-constant mean selected-level error **0.100**. Each slider scored by a same-kind model refit excluding the held title's pairs, slider rows and damage windows (true whole-title-out; per-slider hyperparameter reselection). Per-level score = utility of that level versus the mean of the other six (margin-free latent score); rank 0 = chosen level top-ranked. Censored 1.0/1.6 choices are in-range ordinal evidence only, never exact-optimum regression. Train-fold best constant uses the most frequent chosen level among other titles (no held-title leakage); fixed 1.25 needs no fitting.

| shot | title | chosen | pred_top | rank_err | sel_err | fixed_sel_err | const_sel_err | censored |
|---|---|---:|---:|---:|---:|---:|---:|---|
| slider20 | mad_max | 1.1 | 1 | 1 | 0.10 | 0.15 | 0.00 | None |
| slider03 | severance_s01 | 1 | 1.1 | 1 | 0.10 | 0.25 | 0.10 | at-most |
| slider10 | black_panther | 1.2 | 1 | 2 | 0.20 | 0.05 | 0.10 | None |
| slider13 | f1 | 1.3 | 1.6 | 3 | 0.30 | 0.05 | 0.20 | None |
| slider05 | drive | 1.2 | 1 | 2 | 0.20 | 0.05 | 0.10 | None |
| slider02 | mad_max | 1.1 | 1 | 1 | 0.10 | 0.15 | 0.00 | None |
| slider09 | matrix | 1 | 1 | 0 | 0.00 | 0.25 | 0.10 | at-most |
| slider12 | drive | 1 | 1.1 | 2 | 0.10 | 0.25 | 0.10 | at-most |
| slider04 | severance_s01 | 1.1 | 1 | 1 | 0.10 | 0.15 | 0.00 | None |
| slider17 | oppenheimer | 1.3 | 1 | 6 | 0.30 | 0.05 | 0.20 | None |
| slider01 | john_wick | 1.1 | 1 | 1 | 0.10 | 0.15 | 0.00 | None |
| slider19 | matrix | 1.4 | 1 | 4 | 0.40 | 0.15 | 0.30 | None |
| slider15 | silo_s01 | 1.3 | 1 | 4 | 0.30 | 0.05 | 0.20 | None |
| slider14 | silo_s01 | 1 | 1 | 0 | 0.00 | 0.25 | 0.10 | at-most |
| slider08 | black_panther | 1.1 | 1.1 | 0 | 0.00 | 0.15 | 0.00 | None |
| slider07 | matrix | 1.4 | 1 | 3 | 0.40 | 0.15 | 0.30 | None |
| slider16 | matrix | 1.3 | 1 | 3 | 0.30 | 0.05 | 0.20 | None |
| slider11 | f1 | 1.1 | 1 | 1 | 0.10 | 0.15 | 0.00 | None |
| slider18 | oppenheimer | 1.1 | 1.1 | 0 | 0.00 | 0.15 | 0.00 | None |
| slider06 | john_wick | 1.1 | 1 | 1 | 0.10 | 0.15 | 0.00 | None |

## Credit sensitivity (excluded from primary; scored by primary model)

n=1; accuracy **0.0000**; log-loss **1.6153**; ids `calib5/pair11`.

## Limitations and verdict

MISS on slider generalization: model mean selected-level error exceeds both the fixed-1.25 and train-fold best-constant baselines. Damage LODO passes; A/B title-LOTO beats majority. No full relabel or SD training follows from this ticket; frozen model + feature order + compatible prediction API saved in the v4 cache (the 17 pixel features, not old 10 aggregate features).

## Provenance and reproduction

Cache: `cmake-build-director/loupe-pixels-v4/` (CACHE_VERSION 3). Exact commands, decoded data hashes, per-row census and raw metrics: `model.npz`, `results.json`, `features.npz`, `manifest.json` in that cache. No builds, lints, tests or formatters were run mid-flight; no SDtrainer code was changed.

