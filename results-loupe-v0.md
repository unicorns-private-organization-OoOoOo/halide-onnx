# Loupe v0 results

## Preflight (corrected D>J>V session, full-sequence state)

The earlier J>V first-frame check is superseded. The old slider files were invalid and are preserved intact in `G:/state-aware/slider1_invalid/`; the corrected 140 files were rerendered with fixed detail and explicit look arguments before this check.

`preflight16.py` decoded each full six-second SDR source window serially with CUDA, at the recorded crop and 1920-pixel width. The native observer processed D>J and cut-aware ShotWhite state on **all 2,876 input frames**, then evaluated V plus the common projection at looks **1.25 and 1.6** on frames **0, 12, …, 132**: **240 sampled frames / 480 native observations across all 20 shots**. No frames were skipped in temporal-state updates. This samples the sequence; it does not claim exhaustive pixel safety on the unsampled output frames.

- Full-image APL ratio maximum at 1.6: **1.1000004664**. Budget is 1.1, with absolute floating-point tolerance **1e-4**. The denominator is `203 × mean(Y_source_linear_BT2020)`, not an encoded or subsampled reference.
- Out-of-BT.2020 fraction: **0 on every sampled frame**, both with a `−1e-5 nit` channel tolerance and the strict `<0` test. No nonfinite outputs. **No budget/gamut violations; no levels dropped.**
- The existing native observer also reports APL on a spatial 4×4 sampling grid: maximum **1.10260975**. This is retained as diagnostic evidence, not substituted for the full-image budget integral.
- Weighted chromatic-direction change, 1.6 versus 1.25: worst per-frame p95 **9.298852°** (`slider17`), maximum pixel **106.252867°** (`slider19`). These are maxima of per-frame statistics, not a pooled p95. The high tail is reported, not treated as a budget/gamut failure.
- YuNet ran on the original encoded SDR, not linear-light input: **75 face detections across 7 shots**. Over chromatic pixels in those face-box unions, worst per-frame CIE u′v′ hue drift from 1.25 to 1.6 is **p95 1.718803° / max 2.829775°** (`slider18`). The largest sampled face-box p95 relative to the SDR is **7.583047° at 1.25 / 9.004165° at 1.6**. Frames with no detected/usable face are reported as unavailable, not zero drift.

| Shot | Max full-image APL | Out BT.2020 | Max frame hue p95 ° | Max pixel hue ° | Face instances | Max face hue p95 ° |
|---|---:|---:|---:|---:|---:|---:|
| slider01 | 1.082128096 | 0 | 0.962420 | 9.181798 | 0 | unavailable |
| slider02 | 1.100000349 | 0 | 4.268644 | 30.102039 | 0 | unavailable |
| slider03 | 1.099999991 | 0 | 0.305171 | 0.871915 | 0 | unavailable |
| slider04 | 1.100000349 | 0 | 0.000010 | 3.431750 | 0 | unavailable |
| slider05 | 1.100000257 | 0 | 0.495202 | 48.284299 | 0 | unavailable |
| slider06 | 1.082453265 | 0 | 0.975822 | 13.466994 | 0 | unavailable |
| slider07 | 1.100000466 | 0 | 0.354661 | 1.502848 | 0 | unavailable |
| slider08 | 1.011167711 | 0 | 1.315151 | 3.056953 | 12 | 1.501051 |
| slider09 | 1.030913221 | 0 | 0.001462 | 21.082848 | 8 | 0.066178 |
| slider10 | 1.080579535 | 0 | 0.630669 | 2.538716 | 1 | 0.578611 |
| slider11 | 1.016610605 | 0 | 1.087388 | 2.576112 | 9 | 1.709847 |
| slider12 | 1.014258863 | 0 | 0.690567 | 1.577598 | 23 | 0.892950 |
| slider13 | 1.100000201 | 0 | 0.171099 | 13.337048 | 2 | 0.708911 |
| slider14 | 1.016867010 | 0 | 0.000007 | 0.000068 | 0 | unavailable |
| slider15 | 1.100000150 | 0 | 0.637228 | 5.425077 | 0 | unavailable |
| slider16 | 1.100000064 | 0 | 1.159440 | 12.618399 | 0 | unavailable |
| slider17 | 1.099999798 | 0 | 9.298852 | 14.712902 | 0 | unavailable |
| slider18 | 1.100000290 | 0 | 0.994756 | 3.654669 | 20 | 1.718803 |
| slider19 | 1.100000178 | 0 | 0.224380 | 106.252867 | 0 | unavailable |
| slider20 | 1.042598462 | 0 | 1.156134 | 3.916195 | 0 | unavailable |

Raw per-frame values, source and native commands, frame counts, face boxes and tolerances: `G:/state-aware/slider1/preflight16.json`. Native observer SHA-256: `32fadc6bf7484215f0611418686b3a3ad93847b622b9250ffd770cc33bae10ec`. Runtime **555.76 s**. The old `slider18` flag was an over-strict floating-point comparison, not a MaxFALL issue.

## Method

This run supersedes the invalid earlier v0 numbers. No damage-accuracy target was used to select parameters.

Serial CPU ffmpeg; 3 frames per file at approximately 0, 2 and 4 seconds, 640-pixel width, source crop preserved. RGB48LE is full-range **RGB**, not BGR. ffmpeg inverts BT.2020 YCbCr; numpy applies ST 2084 per channel (c2=2413/128, c3=2392/128). No arbitrary range rescale or RGB/XYZ matrix. Original SDR sources use gamma 2.4 → linear BT.709 → BT.2020, white=203 nits. Reference source paths, timestamps, crop, decoder commands and metadata are recorded in the local cache manifest.

One `extract_pair()` path, **17 features**: colourfulness, lightness, contrast, skin_colourfulness, skin_lightness, sky_colourfulness, sky_lightness, neutral_colourfulness, neutral_lightness, skin_hue_drift, skin_chroma, face_count, near_white_tint, black_floor, highlight_clip, sky_hue_gain, edge_gain. A/B = F(B,SDR)−F(A,SDR); y=1 means B wins. Three sampled differences are averaged per row. No 12-dimensional aggregate training path and no title-substring window matching. Exact set/clip/start keys; legacy sources follow render_calib.py's original ordered inventory lookup. Barbie start is 44.56s, from the review README, not 44.0s. All six directional v4review2 A/B render pairs actually exist and were decoded; their key-matched versions are retained, with no Barbie substitution.

Damage uses **10 slider shots**, clean **look 1.2** (authorized substitute: look_1.25.mp4 does not exist). The SDR reference is always the original source in shots.json, never a slider HDR render. Skin +2/+5/+10° rotates Ct/Cp in genuine BT.2100 ICtCp inside YuNet boxes only; absent faces are explicitly skipped. Black lifts add 0.2/0.5/1 nit. White tint adds Ct=0.01,Cp=0.005 in bright neutral source regions. Highlight clipping caps luminance at the clean frame's 95th percentile above 1 nit, preserving RGB ratios. No-op defects are skipped with reasons. Training uses F(damaged,SDR)−F(clean,SDR); direct F(damaged,clean)−F(clean,clean) is recorded separately as diagnostics. No invented masks, feature-level perturbations or substitutions for missing render versions.

GP: odd RBF + linear covariance on pair differences, amplitude shrinks both components. Soft targets use y·logΦ(f/σ)+(1−y)·logΦ(−f/σ), with weighted derivatives and symmetric Laplace solve. Prediction is Φ(μ/√(σ²+latent variance)), variance subtracts sum(V²). Noise floor σ≥1 (parent-directed correction superseding the earlier 0.1–0.5 grid), amplitude {0.25,0.5,1,2}, noise {1,2}. Linear BT has zero intercept and L2 {0.1,1,10}. Both use the same fold-local RMS scaling of training differences, without centering. Damage weight=0.5; all real rows have weight1. Only explicit A/B/v3/v4 picks are hard-scored. Weak picks use target0.7 for the chosen side, A-implied uses P(B)=0.4; noncontrol same/nopref targets are0.5. Mixed/unclear and identical-setting controls are excluded. Hyperparameters use inner title-held-out hard-pick log-loss, never damage accuracy; outer headline predictions are nested OOF on hard picks only. All same-title rows, including weak/ties and damage, are excluded together from the held-out title. Final parameters use hard-pick LOTO, then models refit on all permitted hard/soft rows.

**Actual default: linear**, selected by nested hard-pick OOF log-loss; both GP and linear BT remain explicit load_model options. Model arrays, scale, feature names, selected default and evidence are saved locally alongside the cache. Accepted slider records: 0; log present: False. Each accepted choice contributes six chosen-versus-other-level pixel comparisons, weight=absolute level distance/0.1 and literal latent margin=absolute level distance (0.1–0.6). Probit trains y·logΦ((f−m)/σ)+(1−y)·logΦ((−f−m)/σ); BT uses the analogous signed-margin logistic objective. A/B and damage margins are zero. Censored1.0/1.6 endpoints provide only in-range ordinal constraints, never an exact optimum regression. These auxiliary rows follow title-held-out exclusion and never enter the hard A/B metric denominator; empty/absent logs contribute zero rows. Latest accepted record per shot is used.

## Numerical checks

PQ anchors/round-trip; ICtCp masked +5deg hue; pixel defect responses; soft/margin probit and BT finite-difference gradients/curvatures; GP/BT sign, swap symmetry, zero-difference, MAP stationarity and posterior variance; censored slider constraints and positive-margin separation checks passed.

Decoded clean slider peak range: 18.476–970.759 nits across sampled frames; peaks are not expected to equal the native preflight's different look/processing path.

## Row census

42 preference records; 16 explicit hard non-control picks; 16 hard kept, 0 hard dropped. Training also uses 4 weak/implied and 14 same/nopref rows, plus 0 accepted-slider constraints; these do not increase the scored denominator.

| line | set/clip | start | pick | disposition | reason |
|---:|---|---:|---|---|---|
| 1 | review/barbie_full44 | 44.56 | B | kept | exact key/provenance, both renders and original SDR decoded |
| 2 | calib/sv_look | 12.88 | B | kept | exact key/provenance, both renders and original SDR decoded |
| 3 | calib/noc_look | 9.05 | B | kept | exact key/provenance, both renders and original SDR decoded |
| 4 | calib/cat_look | 0.5 | same | kept | exact key/provenance, both renders and original SDR decoded |
| 5 | calib/hg_look | 0.5 | B | kept | exact key/provenance, both renders and original SDR decoded |
| 6 | calib/dune_det | 83.33 | A | kept | exact key/provenance, both renders and original SDR decoded |
| 7 | calib/qp_det | 41.08 | B | kept | exact key/provenance, both renders and original SDR decoded |
| 8 | calib/sv_det | 77.75 | same | kept | exact key/provenance, both renders and original SDR decoded |
| 9 | calib/qp_ctl | None | same | excluded | identical A/B settings: control |
| 10 | calib2/pair01 | 12.88 | B | kept | exact key/provenance, both renders and original SDR decoded |
| 11 | calib2/pair02 | 17.27 | unclear | excluded | no explicit directional preference |
| 12 | calib2/pair03 | 77.75 | B | kept | exact key/provenance, both renders and original SDR decoded |
| 13 | calib2/pair04 | 9.05 | B-weak | kept | exact key/provenance, both renders and original SDR decoded |
| 14 | calib2/pair05 | 12.8 | B | kept | exact key/provenance, both renders and original SDR decoded |
| 15 | calib2/pair06 | 74.16 | same | kept | exact key/provenance, both renders and original SDR decoded |
| 16 | calib2/pair07 | 83.33 | same | kept | exact key/provenance, both renders and original SDR decoded |
| 17 | calib2/pair08 | 19.64 | same | excluded | identical A/B settings: control |
| 18 | calib3/pair01 | 63.92 | nopref | kept | exact key/provenance, both renders and original SDR decoded |
| 19 | calib3/pair02 | 42.46 | nopref | kept | exact key/provenance, both renders and original SDR decoded |
| 20 | calib3/pair03 | 102.83 | nopref | kept | exact key/provenance, both renders and original SDR decoded |
| 21 | calib3/pair04 | 75.28 | nopref | kept | exact key/provenance, both renders and original SDR decoded |
| 22 | calib3/pair05 | 80.5 | A-implied | kept | exact key/provenance, both renders and original SDR decoded |
| 23 | calib3/pair06 | 33.0 | nopref | kept | exact key/provenance, both renders and original SDR decoded |
| 24 | calib3/pair07 | 26.5 | nopref | kept | exact key/provenance, both renders and original SDR decoded |
| 25 | calib3/pair08 | 39.08 | nopref | kept | exact key/provenance, both renders and original SDR decoded |
| 26 | calib3/pair09 | 19.52 | B | kept | exact key/provenance, both renders and original SDR decoded |
| 27 | calib3/pair10 | 71.03 | B | kept | exact key/provenance, both renders and original SDR decoded |
| 28 | calib3/pair11 | 33.5 | B | kept | exact key/provenance, both renders and original SDR decoded |
| 29 | calib3/pair12 | 10.0 | same | excluded | identical A/B settings: control |
| 30 | v4review2/pair01 | 12.88 | nopref | kept | exact key/provenance, both renders and original SDR decoded |
| 31 | v4review2/pair02 | 102.83 | same | kept | exact key/provenance, both renders and original SDR decoded |
| 32 | v4review2/pair03 | 80.5 | v4 | kept | exact key/provenance, both renders and original SDR decoded |
| 33 | v4review2/pair04 | 17.27 | same | kept | exact key/provenance, both renders and original SDR decoded |
| 34 | v4review2/pair05 | 71.03 | v4 | kept | exact key/provenance, both renders and original SDR decoded |
| 35 | v4review2/pair06 | 75.28 | v4 | kept | exact key/provenance, both renders and original SDR decoded |
| 36 | v4review2/pair07 | 12.88 | mixed | excluded | no explicit directional preference |
| 37 | v4review2/pair08 | 102.83 | mixed | excluded | no explicit directional preference |
| 38 | v4review2/pair09 | 80.5 | v4-weak | kept | exact key/provenance, both renders and original SDR decoded |
| 39 | v4review2/pair10 | 17.27 | v3-weak | kept | exact key/provenance, both renders and original SDR decoded |
| 40 | v4review2/pair11 | 71.03 | unclear | excluded | no explicit directional preference |
| 41 | v4review2/pair12 | 75.28 | v4 | kept | exact key/provenance, both renders and original SDR decoded |
| 42 | v4review2/pair13 | 71.03 | same | excluded | identical A/B settings: control |

## Nested leave-one-title-out

n=16 hard picks over **9 actual titles**; 34 total hard/soft training rows. Majority probabilities are the training fold's explicit hard B-pick rate; soft targets never enter its rate or scored denominator.

| model | accuracy | log-loss |
|---|---:|---:|
| gp | 0.6875 | 0.6076 |
| linear | 0.8750 | 0.4666 |
| majority | 0.7500 | 0.6192 |

Final parameters: `{"gp": {"sigma": 1.0, "sv": 2.0}, "linear": {"l2": 0.1}}`.

### OOF reliability (actual default)

| probability bin | n | mean p(B) | observed B rate |
|---|---:|---:|---:|
| 0.2–0.4 | 2 | 0.351 | 0.000 |
| 0.4–0.6 | 6 | 0.492 | 0.667 |
| 0.6–0.8 | 7 | 0.700 | 1.000 |
| 0.8–1.0 | 1 | 0.953 | 1.000 |

### Per-hard-row OOF probabilities

| row | y(B) | GP | linear BT | majority |
|---|---:|---:|---:|---:|
| review/barbie_full44 | 1 | 0.5268 | 0.5236 | 0.7333 |
| calib/sv_look | 1 | 0.5138 | 0.6314 | 0.6923 |
| calib/noc_look | 1 | 0.4907 | 0.5492 | 0.7692 |
| calib/hg_look | 1 | 0.5709 | 0.6305 | 0.7692 |
| calib/dune_det | 0 | 0.4677 | 0.3098 | 0.8000 |
| calib/qp_det | 1 | 0.5536 | 0.6218 | 0.7333 |
| calib2/pair01 | 1 | 0.4922 | 0.4336 | 0.6923 |
| calib2/pair03 | 1 | 0.4951 | 0.7719 | 0.6923 |
| calib2/pair05 | 1 | 0.6470 | 0.7849 | 0.7143 |
| calib3/pair09 | 1 | 0.6649 | 0.9530 | 0.7143 |
| calib3/pair10 | 1 | 0.5845 | 0.7230 | 0.7692 |
| calib3/pair11 | 1 | 0.6443 | 0.7385 | 0.7333 |
| v4review2/pair03 | 0 | 0.4401 | 0.3927 | 0.8000 |
| v4review2/pair05 | 0 | 0.4825 | 0.5262 | 0.7692 |
| v4review2/pair06 | 1 | 0.4984 | 0.5123 | 0.7692 |
| v4review2/pair12 | 0 | 0.5288 | 0.4086 | 0.7692 |

## Damage leave-one-type-out

50 shot/type rows; every shot of the named held-out type is excluded together, including preprocessing. The three hue magnitudes and three lift magnitudes are separate types; this is not leave-one-defect-family-out. Each fold selects parameters by hard-pick LOTO using only the remaining damage types. Clean preferred iff p(damaged>clean)<0.5; ties count as failures.

| type | n | GP accuracy | linear BT accuracy |
|---|---:|---:|---:|
| skin_hue_2deg | 2 | 1.0 | 1.0 |
| skin_hue_5deg | 2 | 1.0 | 1.0 |
| skin_hue_10deg | 2 | 1.0 | 1.0 |
| black_lift_0.2nit | 10 | 1.0 | 1.0 |
| black_lift_0.5nit | 10 | 1.0 | 1.0 |
| black_lift_1nit | 10 | 1.0 | 1.0 |
| white_tint | 4 | 1.0 | 0.75 |
| clip | 10 | 0.5 | 0.5 |

Overall GP **0.9000**; linear BT **0.8800**. Actual-default target ≥0.9: **MISS**. No target-driven selection or label flipping.

Skipped frame/defect combinations: 97; reasons: no YuNet face boxes; no invented face mask (78); no bright neutral source pixels (19).

## Per-defect contributions

Final-fit absolute linear logit contributions (or nonadditive GP group-ablation effects), normalized within each row set. These are learned model contributions, not causal certification and not forced to match the injected type.

| evaluated rows | skin | black_floor | white_tint | clip | gamut_sky | detail_tone |
|---|---:|---:|---:|---:|---:|---:|
| hard A/B | 0.2529 | 0.0037 | 0.2241 | 0.0000 | 0.4554 | 0.0639 |
| all damage | 0.1283 | 0.0917 | 0.1261 | 0.0942 | 0.1934 | 0.3663 |
| skin_hue_2deg | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| skin_hue_5deg | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| skin_hue_10deg | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| black_lift_0.2nit | 0.0999 | 0.0656 | 0.1564 | 0.0000 | 0.2525 | 0.4256 |
| black_lift_0.5nit | 0.1174 | 0.0973 | 0.1323 | 0.0000 | 0.2338 | 0.4191 |
| black_lift_1nit | 0.1260 | 0.1347 | 0.1168 | 0.0000 | 0.2155 | 0.4070 |
| white_tint | 0.0000 | 0.0000 | 0.9838 | 0.0000 | 0.0162 | 0.0000 |
| clip | 0.0028 | 0.0000 | 0.0102 | 0.8312 | 0.0048 | 0.1510 |

Direct damage diagnostics (same clean frame reference; no fabricated response):

| type | skin hue p95 delta (deg) | black floor delta (nit) | white tint delta (ICtCp) | clip fraction delta |
|---|---:|---:|---:|---:|
| skin_hue_2deg | 2 | 6.24979e-06 | 0 | 0 |
| skin_hue_5deg | 5 | 1.47256e-05 | 0 | 0 |
| skin_hue_10deg | 10 | 2.68305e-05 | 0 | 0 |
| black_lift_0.2nit | 0.470727 | 0.2 | 2.44577e-05 | 0 |
| black_lift_0.5nit | 0.811265 | 0.5 | 5.98341e-05 | 0 |
| black_lift_1nit | 1.15546 | 1 | 0.000115614 | 0 |
| white_tint | 0 | 0 | 0.0111803 | 0 |
| clip | 0 | 0 | 0.00013506 | 0.0217001 |

## Limits

Tiny preference sample; B-side imbalance; one-frame-reference masks per sampled frame; downscaled spatial evidence, not temporal quality or banding certification. Damage LODO tests unseen magnitudes/types on already represented source shots, not unseen titles. Test-set metric improvements are not guaranteed; the measured result above is authoritative.

## Historical aggregate-BT comparison

The [earlier SD-net 3 report](docs/state-aware-execution/results-sd-net-3.md) recorded the original 10-feature aggregate BT on the same **16 hard picks / 9 titles**: **14/16 at λ=0.3**, **13/16 at λ=1 or 3**, versus majority **12/16**. Its persisted fit used λ=1. The corrected pixel-feature BT default is **14/16**, versus the corrected optional GP **11/16** and majority **12/16**. These historical and current runs use different features and hyperparameter-selection protocols; the old report supplies no comparable nested OOF log-loss, so none is invented.

## Corrected slider session and viewer

**Do not use the archived initial session.** Its renderer selected `D>J>F` and placed the requested look in the detail-multiplier argument slot. The entire old `slider1` directory was renamed to `G:/state-aware/slider1_invalid/`, without deleting its files. All **20 × 7** playable files in the new `slider1` were rebuilt.

The corrected command contract is `state_aware_stream.exe W H D>J>V 1.6 4 1.0 LOOK`: detail multiplier is exactly **1.0**, look is **1.0–1.6 in 0.1 increments**, and the executable is explicitly `cmake-build-director/bin/Release/state_aware_stream.exe`. Each six-second source is CUDA-decoded once to local storage, then its seven levels are processed serially; no concurrent source decodes. The proven render_calib2/render_ab HDR10 path supplies NVENC Main10, rewritten BT.2020/PQ/limited-range VUI, ST 2086 and CLL SEIs. Pair-max light means maxima over all seven levels of the shot, not per-level metadata.

Completed **2026-10-30 15:21:55–15:54:33 local**, **32 min 38 s**, including decoded-file proof on three preregistered shots and full ffprobe checks. Every level passed codec/profile/pixel-format/VUI, all keyframe ST 2086/CLL, frame-count, frame-rate, geometry, duration and starting-timestamp checks. Native outputs were checked against decoded source frame counts; copies to G: were SHA-256 verified. A six-second source window contains **143 or 144 frames at 24000/1001 fps** depending on seek alignment; every level within each shot has identical timing and geometry.

Each shot has `provenance.json` containing the full source decode/native stream/encode/mux/probe command arrays, native and source-input SHA-256s, measured per-level light values, common light metadata and verified output hashes. Session summary: `G:/state-aware/slider1/verification.json`.

### Decoded-file proof

Shots were fixed in advance: slider01, slider02 and slider18. Every 12th decoded frame at each of the seven levels was converted from BT.2020 PQ to linear nits and measured by the native `observe_probe --sequence` using the corresponding original SDR frame. Mean chroma and outside-709 fraction increase at **every** look step for all three. The exact native D/J output (before V formation) has the **same SHA-256 across all seven levels** in each proof shot, proving the detail stage is unchanged.

| Shot | Mean chroma, 1.0 → 1.6 | Outside-709 fraction, 1.0 → 1.6 | Both monotonic | Post-formation edge-gain relative span | D/J output |
|---|---|---|---|---:|---|
| slider01 | 0.125414 → 0.144182 | 0.005583 → 0.597465 | yes | 1.112% | bit-identical |
| slider02 | 0.083940 → 0.106937 | 0.002386 → 0.514046 | yes | 0.300% | bit-identical |
| slider18 | 0.080331 → 0.099955 | 0.001995 → 0.335649 | yes | 0.824% | bit-identical |

The first shot narrowly exceeds the originally declared 1% post-formation edge-gain-flat criterion (1.112% versus 0.300% and 0.824%). This criterion was not loosened or hidden: look changes colour and brightness at edges after formation, whereas the actual upstream D/J output is bit-identical. This is a post-formation measurement change, **not a detail-setting change**. Full seven-level means, per-frame native readings and checks remain in each proof shot’s `proof.json`.

### Selection and interaction

The retained selection has **10 title groups, 2 shots each**, including each series as one title. The original selector used a feature-spread proxy rather than calibrated posterior uncertainty; that limitation is recorded rather than claiming GP-uncertainty selection. The two John Wick windows overlap, so they are not independent scene examples.

The viewer now loads an actual seven-file mpv playlist with loop-file and keep-open. Keys **1–7 / Left / Right** work in the mpv window; file-loaded callbacks restore position and pause state without a fixed sleep. **Enter / Space** accepts. **q / Escape / closing the window aborts without logging**. Start level and shot order are random, accepted shots resume from the JSONL log, and each accepted record contains shot, chosen/start level, elapsed seconds and condition. Lower endpoint 1.0 is `at-most`; upper endpoint 1.6 is `at-least` (censored, not an exact optimum).

Tested the same Lua key handlers through real mpv keypress commands on a local copy of corrected HDR slider01: 4 → Right → Left → 7 preserved paused playback at exactly **1.500000 s** at each step; Enter produced one accepted 1.6 record with the random 1.2 start, condition and elapsed time. Separate acceptance/abort/lower-endpoint checks showed q adds no record and 1.0 logs `at-most`. Tests used software decode/null output and isolated C: logs, not the user’s preference file; HDR display appearance was not visually assessed. Evidence: `C:/tmp/slider-hdr-view-check-7_z7jogt/evidence.json`.

PowerShell launch command:

```powershell
& 'C:/Users/samha/AppData/Local/Programs/Python/Python313/python.exe' 'C:/converter-project/halide-onnx-scene-director/tools/state_aware/slider_view.py' --condition=calib-ok
```

`G:/state-aware/slider1/README.txt` contains the three-step instructions.

## Manifest weights and SD-net output range

`sd_preference.py` now reads the supplied manifest once (`--manifest`, default `G:/state-aware/sd-labels-films/manifest.json`) and resolves sample weights by exact identity/title/start metadata. Explicit row weights override metadata; ambiguous differing weights are errors. Hardcoded series-name weights were removed. Legacy records with no matching metadata remain weight 1.0; this is not a guess that an unrecognized series is a film.

`sd_net.py` consumes each label’s weight, then the source record’s weight, with a legacy default of 1.0; label generation preserves the manifest shot weight. Both the BT likelihood gradient/Hessian and the actual net loss/gradient are weighted. Net batches use global objective normalization so a homogeneous low-weight batch does not cancel its own weight. Initialization uses the weighted target mean.

The actual label grid is now **[1.0, 1.6] in steps of 0.05**, matching `look = 1.0 + 0.6 × sigmoid(mean)`. Existing observer anchors remain 1.1, 1.25 and 1.5; labels outside those measured anchors are explicitly described as extrapolations, not newly measured features.

Production-path toy checks passed:
- BT fit, one row-set at weight 1 versus duplicate row-sets at 0.5: parameter max difference **0.000e+00**; split-weight test **1.110e-16**.
- Net weighted objective: **0.006667 versus 0.006667**, difference **0.000e+00**. One actual forward/backward pass on duplicate half-weight inputs: maximum relative parameter-gradient difference **1.251e-05** (float32 accumulation tolerance 1e-4).
- Manifest lookup/ambiguity and invalid-weight checks passed as part of the preference toy check.
These establish equivalent weighted objectives/gradients, not identical stochastic optimizer trajectories under different batch sizes. No production net retraining was run.

