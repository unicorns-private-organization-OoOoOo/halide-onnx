# Director step 5: shots, v3 runtime params, edge-gain trigger, rule 2, review pair

## 1. Shot detection (`tools/state_aware/shots.py`)

Histogram + structure difference on 480x270 source luma; flash guard skips
single-frame spikes. Logs `<title>_shots.json` with cuts + shot spans to
`G:/state-aware/director/`; thumbnails for 5 shots per trailer in
`G:/state-aware/director/cuts/`.

- Alien ROMULUS trailer: 85 cuts / 86 shots. Spot thumbs (shots 0,1,5,20,40)
  are all genuine distinct shots.
- Barbie Full Trailer: dense cuts with burst false-cuts around t=17-18 s and
  t=33-35 s (frames 425-435, 793-801: strobe/flash sequences the guard misses).
  Thumbs for shots 0-4 confirm real cuts at 5.0/6.0/11.0/11.2 s; shot4_11.7s is
  inside the strobe burst — likely a false cut.
- Misses/false cuts not exhaustively quantified; strobe handling is the gap.
- Per-shot observer jsonl keyed by shot id: NOT done — logs remain per-window.

## 2. v3 runtime params (`look`, `amp_max` inputs on sa_formation)

`state_aware_stream` takes `[LOOK] [AMP_MAX]` (defaults 1.25/700);
`chain_main` passes defaults. JD4 joint rule untouched (its N=700/P=1000/B=1.1x
assumptions are budget-side, independent of formation look).

- Bit-identity: new Release exe defaults vs old main exe on Alien 29 s, 48 frames:
  md5 4ac4eb99f776 both — IDENTICAL.
- Look direction (Alien 29 s): look 1.0 vs 1.25 gives outside_709 0.0 vs 0.0032,
  outside_p3 0.0 vs 0.0004; apl_ratio 1.0353 both (budget respected, <= 1.1).
- Barbie 44 s: outside_709 0.0514 (1.25) -> 0.0002 (1.0); apl 1.0796 both.

## 3. Step 5a: edge/flat dark HF gain split (primaries-fixed, raw energies)

| clip | base edge (n_ref->n_out, ratio/p90) | JD4 edge | base flat | JD4 flat |
|---|---|---|---|---|
| Alien 29 s | 2.087->2.089, 1.001/1.001 | 2.087->2.635, 1.252/1.279 | 0.566->0.573, 1.012 | 0.566->0.187, 0.337 |
| Alien 72 s | 1.802->1.803, 1.001/1.002 | 1.802->2.198, 1.220/1.316 | 0.838->0.842, 1.005 | 0.838->0.294, 0.425 |

JD4's edge-pixel dark gain (1.25/1.22, p90 1.28/1.32) is clearly above base
(1.00) — the "JD4 sharpens source blocks" signal. Observer now reports
`edge_gain`/`flat_gain`; `direct.py` trigger switched to edge_gain > 1.15.
Crops (base|JD4 tone-mapped + raw PQ npz) in `G:/state-aware/director/crops/`:
alien29 f10 (32.33 s), f11 (32.67 s); alien72 f11 (75.67 s), f10 (75.33 s).

Probe loop with edge trigger: Alien 29 emult 1.0->0.64, edge 1.252->1.143;
Alien 72 emult 1.0->0.64, edge 1.220->1.096; Barbie 27 emult 0.64, edge 1.238->1.149
(edge_gain needs no shadow gate, so it fires on bright clips too).

## 4. Rule 2 (look step-down on outside_709 > 0.02): FIRES on Barbie 44 s

look 1.25 -> 1.15, out709 0.0514 -> 0.0091 (under threshold, loop stops after
2 probes). apl_ratio 1.0796 unchanged (budget respected).

## 5. Review pair (user request, Barbie 44 s)

- `G:/state-aware/director/review/barbie_full44_JD4.mkv` (copied from AB, jd4=A)
- `G:/state-aware/director/review/barbie_full44_SD.mkv` (D>J>F, emult 1.0, look 1.15)
- Verified: 1920x960, 24000/1001, 9.969 s, smpte2084/bt2020, MaxCLL 698/MaxFALL 111 both.
- README.txt quotes the rule2 decision trace.
- Deleted alien29_SD.mkv (wrong-source render); alien29_JD4.mkv kept.

Observer speed note: subsample-first rewrite + hoisted float32 matrices
(kept Y-based gamut tol); current ms/frame not re-measured this step.

## 6. Calibration 2: stronger look and detail controls

The first calibration favoured the default look/detail over the weaker rule outputs.
No relabelling or training was performed in response; a second blind calibration
tests higher settings instead. V3 formation mathematics and its hard budget remain
unchanged. `state_aware_stream` now explicitly accepts finite E_MULT in `[0, 1.5]`.
For gain 1.6 and E_MULT 1.3, the J target gain is `1 + (1.6 - 1) * 1.3 = 1.78`;
the existing per-pixel `g_max=3.5` cap is unchanged. Five captured frames produced
byte-identical default PQ output with the old and rebuilt stream executables.
On one bright and one dark frame, E_MULT 1.3 was byte-identical to an explicit
J target gain of 1.78, and differed from the default output on 0.285% and 14.568%
of channel samples respectively.

`state_aware_chain --look` exposes the existing formation input for unquantised
native-float preflight. `calib2_preflight.py` evaluated 15 frames at 1920 pixels
wide (five windows, offsets 0/2/5 seconds) at each of 1.25, 1.4 and 1.55.
Metrics use native BT.2020-nit arrays before PQ encoding, cast to float64 for
analysis. Source-frame and native-output SHA-256 values, commands and all
per-frame measurements are recorded in
`G:/state-aware/director/calib2-evidence/preflight.json`.

| Look | Largest APL ratio | Outside-P3 range | Outside-BT.2020 | Largest per-frame hue-direction p95 vs 1.25 |
|---|---:|---:|---:|---:|
| 1.25 | 1.100000112 | 0–65.625% | 0% | 0 degrees |
| 1.4 | 1.100000114 | 0–72.789% | 0% | 0.738 degrees |
| 1.55 | 1.100000115 | 0–76.875% | 0% | 0.852 degrees |

No nonfinite, negative or over-1000-nit components were observed. The largest
component was 691.87 nits. Hue-direction angles use the formation's weighted
linear-RGB chromatic coordinates, with a fixed source/baseline chromatic mask;
near-neutrals are counted as excluded, not assigned arbitrary hue. No chromatic
pixels were lost. At look 1.55 the largest per-frame direction p99 was 1.645
degrees and the largest single-pixel change was 4.233 degrees. CIE u'v' hue
diagnostics are recorded separately (largest per-frame p95: 1.112 degrees).
These observations support retaining 1.55 for this calibration, not a universal
hue-preservation guarantee or a preference claim. P3 occupancy intentionally
increases, while the native BT.2020 gamut and 1.1 APL budget remain respected.
The skin-heavy window was selected by eye from the Civil War TLR-1 thumbnails:
a close-up of a woman seated in a car at approximately 13.2 seconds.

The blind renderer is `render_calib2.py`; it uses explicit source records, decodes
once per pair, checks child exit statuses and complete-frame counts, and uses
the existing `render_ab` encoder and pair-max HDR10 metadata helpers. Evidence
and the render plan stay outside the review directory; A/B settings stay in
`key.json`, not the README. Calibration-1 files are unchanged.

Calibration-2 render completed and all 16 files passed the pinned ffprobe
verification: HEVC Main 10, PQ/BT.2020/BT.2020nc limited range, mastering-display
and pair-max CLL/FALL SEI on the first frame and every key frame. Each pair has
identical dimensions, frame rate, frame count, duration and first PTS (zero).
Nominal six-second windows contain 143–144 frames (5.959–6.006 seconds, depending
on source rate/start alignment); paired sides match exactly. The control files
are byte-identical. Files are `G:/state-aware/calib2/pair01_{A,B}.mkv` through
`pair08_{A,B}.mkv`; the README uses `A / B / same` plus optional reason tags.
The machine-readable verification is kept in
`G:/state-aware/director/calib2-evidence/verification.json`, outside the blind
review directory. No calibration labels or training data were changed.


## 7. Calibration 3: per-shot colour preferences and shared features

`G:/state-aware/calib3/` contains twelve numbered blind pairs, six seconds nominal
per window: eleven compare look 1.25 against 1.5, and one is an identical control.
Detail remains at E_MULT 1.0 throughout. Neither historical director rule is
applied. This is preference-data collection, not a new fitted director.

All sources belong to the training split. The coverage is two animation windows
(new Spider-Verse content, not either previously compared window), two neon/night,
two daylight landscape/sky, two saturated production-design, one daylight-face,
one mixed/coloured-light face, and one low-saturation drama, plus the control.
Source thumbnails guided selection; six-second windows can contain trailer cuts.
The explicit source records, starts and categories are in
`G:/state-aware/director/calib3-evidence/plan.json` (seed 20261025).

The existing `render_calib2.py`/`render_ab` path rendered serially and verified
all 24 files: HEVC Main 10, PQ, BT.2020/BT.2020nc limited range, mastering-display
and pair-max CLL/FALL SEI on every key frame. Within every pair, dimensions,
frame rate, frame count, duration and timestamps match; first PTS is zero.
The windows contain 143–144 frames at 24 or 24000/1001 fps, with actual durations
5.959–6.006 seconds. The control files are byte-identical. Verification reported
zero problems; rendering plus verification took 339.83 seconds, not a runtime
throughput benchmark. Files are `pair01_{A,B}.mkv` through `pair12_{A,B}.mkv`.
The README gives only the `A / B / same` response format; the answer mapping is
in `key.json`, to be opened after scoring. Verification stays outside the review
folder at `G:/state-aware/director/calib3-evidence/verification.json`.

### Shared observer and face feature table

`tools/state_aware/calib_features.py` collected all 28 pairs (8 + 8 + 12) into
`G:/state-aware/director/calibration-features/features.jsonl` and `features.csv`.
There are **23 unique source windows, 276 sampled SDR frames and 552 native
look observations**. Each window uses every twelfth decoded frame (12 samples).
Repeated windows share one measured payload; 28 pairs are not 28 independent
scenes. `manifest.json` records pair-to-window identities, executable/model hashes,
detector settings and sampling; `windows/` holds per-sample readings and boxes.
Collection completed in 148.67 seconds, including decoding and process startup.

The new `calib_observe` executable runs the unchanged native D>J>F chain at
E_MULT 1.0, looks 1.25 and 1.5, and amplitude ceiling 700. It measures the formed,
projected BT.2020 float output before PQ encoding. It retains the existing native
observer fields (including outside-709/P3, APL ratio, dark-edge gain/fraction,
above-600 fraction and sampled peak luma) and adds CIE u'v' source/output chroma
means, output RMS, chroma ratio, chromatic coverage and neutralized fraction.
The chroma mask is fixed from the source: reference luminance above one nit and
D65 chroma radius above 0.005; empty masks remain null with explicit valid counts.
These are sampled observer features, not a replacement for the hard full-frame
budget or peak enforcement. All historical pairs use these same fixed-look,
full-detail counterfactuals, not their original varying A/B detail settings.
The table stores key paths and pair IDs, but no A/B setting mapping or new picks.

Face coverage uses **Python/OpenCV 4.13.0 FaceDetectorYN on CPU**, with the pinned
`face_detection_yunet_2023mar.onnx`, not an encrypted `.hxm` or native Session.
Input is the matching SDR sample, BGR8, stretched to 640 square; confidence 0.6,
NMS IoU 0.3, top-k 5000. Clipped boxes are mapped back to the frame, and their
union area is divided by frame area. This is detected bounding-box coverage,
not a skin mask or guaranteed face recall. The daylight and mixed-light face
windows measured mean coverage 2.3175% and 3.3284% respectively (p95 3.7714%
and 8.9336%). Aggregates retain mean, p50, p95, min, max and valid sample count.

The helper built successfully in the worktree build directory. On a 1921x805
pattern, native source-chroma error versus the float64 formula was 2.34e-7;
output-chroma means differed from the existing unquantised native-chain reference
by at most 9.69e-8, and chroma ratios by at most 1.28e-6. Neutral/black masks
produced null chroma statistics; a truncated one-byte input failed with exit 1.
The pinned YuNet model detected one face in the existing reference image
`mpv-shot0006.jpg` (confidence 0.849892); overlapping-box union area also passed.
Evidence is `G:/state-aware/director/calib3-evidence/feature-proof.json`.

No earlier preferences, labels, training data or review videos were changed.
Calibration 3 remains unscored; no relabelling or model training was performed.


## 8. Calibration 4: skin-limit downward comparison

`G:/state-aware/calib4/` contains six numbered blind pairs, six seconds nominal
per window: five compare look 1.25 against 1.1, and one is an identical control.
Detail remains at E_MULT 1.0 throughout. Neither historical director rule is
applied. This is preference-data collection, not a new fitted director.

All sources belong to the training split. The categories are Civil War 19.52 s
(the opening shot reported cooked even at 1.25), one Oppenheimer face shot, one
brown/dark-skin face window, one warm/tungsten-lit face window, and one cool
daylight face window, plus the control. The explicit source records, starts and
categories are in `G:/state-aware/director/calib4-evidence/plan.json`
(seed 20261026).

The existing `render_calib2.py`/`render_ab` path rendered serially and verified
all 12 files: HEVC Main 10, PQ, BT.2020/BT.2020nc limited range, mastering-display
and pair-max CLL/FALL SEI on every key frame. Within every pair, dimensions,
frame rate, frame count, duration and timestamps match; first PTS is zero.
Verification reported zero problems; rendering plus verification took 215.99
seconds. Files are `pair01_{A,B}.mkv` through `pair06_{A,B}.mkv`. The README
gives only the `A / B / same` response format; the answer mapping is in
`key.json`, to be opened after scoring. Verification stays outside the review
folder at `G:/state-aware/director/calib4-evidence/verification.json`.

The shared feature table now covers all four rounds: **34 pairs, 27 unique
windows, 324 sampled frames**. Every window is measured with fixed-look
full-detail counterfactuals at looks 1.1, 1.25 and 1.5, so the downward
calib4 labels have a matching 1.1 counterfactual and earlier rounds keep
cross-round comparability. The signature covers the look set, so the look-set
change invalidated the earlier windows and they were re-measured; four calib4
windows were newly measured and two shared earlier payloads. Collection of the
three-look table completed in 208.11 seconds. Calibration 4 remains unscored;
no relabelling or model training was performed.


