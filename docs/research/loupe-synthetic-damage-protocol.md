# Loupe: frozen synthetic-damage injection protocol

Status: **FROZEN for generation** (approved). Unblocks the label-starved damage meters
(`loupe-meters-results.md`: no meter validated as a hard gate; halo/banding/pumping "reported, not
gated" until labelled damage exists). Research only; **no new human ratings**, no converter/default/
shipped change. Builds on `loupe-critic-direction.md` §2 (converter-realistic distortions, CVVDP gate,
real calibration anchor) and roadmap §5 "Loupe layer 2: graded synthetic damage pairs".

## 1. Principle and certification boundary

- Inject **converter-realistic** distortions at graded severity on clean renders of already-rated shots.
  The ground-truth label is the known distortion family + level — no human rating needed.
- **Synthetic alone cannot validate a gate** (DGQA synthetic-to-authentic gap). The existing 92 definite
  ratings (44 usable / 44 too dim / 3 overshoot / 1 undetermined, 11 titles) are the **real calibration
  anchor**; synthetic detection is checked against it, never replaces it.
- Gate visibility with **ColorVideoVDP** so only visibly-damaged pairs enter the labelled set (most v5
  pairs were near-invisible — wasted labels). JOD and region-map p99/max recorded for every pair.
- A meter is "validated on synthetic damage" only if it detects its target family monotonically with
  level AND stays specific (silent on clean and on other families) AND does not contradict the real
  anchor. This is a synthetic-detection claim, not observer certification.

## 2. Source material and clean base

- The 30 rated shots / 11 titles from `loupe-meters-protocol.md` (same source windows, crops, budget,
  AMP_MAX, LOOK, display peak). Serial G: reads, BelowNormal priority, outputs on C: under
  `cmake-build-director/loupe-damage/`; intermediates deleted after measurement.
- Clean base = the default-order `D>J>V` render (one decode per shot, aligned by frame index, 12 frames).
  The clean render is the reference for visibility/halo/banding; the source at 203 nit is the reference
  for the lint meters (skin hue, clipping, crush), as in the meters protocol.
- Skin regions: YuNet face + skin mask from the **source** (`skin_look_mask.py`), frozen per shot — never
  recomputed from the damaged candidate.

## 3. Distortion families, injection domain, and level grids

Each family targets one existing meter. Level 0 is the clean identity control. Injection is on the
**pre-encode raw frames** from `run_stream` (parametric, deterministic, seeded); clean and damaged are
each encoded **exactly once with identical settings**. Never decode the encoded clean render, inject,
and re-encode — that second generation adds compression banding/blocking misattributed to the banding
family. Record the realized magnitude per pair.

| family | target meter | injection (domain) | levels |
|---|---|---|---|
| halo | `halo` (PQ overshoot p99) | edge overshoot: +δ bright-side / −δ dark-side at luminance edges (PQ codes) | δ ∈ {0,2,4,8,16} |
| banding | `banding` (CAMBI) | posterize smooth/flat regions to reduced bit depth (PQ codes) | bits ∈ {10,8,7,6,5} |
| skin_hue | `skin_hue_drift` | rotate ICtCp chroma hue in skin mask | θ ∈ {0,2,4,8,16}° |
| skin_chroma | `skin_chroma_excess` | scale ICtCp chroma norm in skin mask | g ∈ {1.0,1.1,1.2,1.45,1.8} |
| new_clipping | `new_clipping` | push the top fraction of pixels (by luma) up to the 1000-nit clip point | clip fraction ∈ {none,0.0005,0.002,0.005,0.01} |
| shadow_crush | `shadow_crush` | multiply shadow luminance by a falling factor (linear nits) | factor ∈ {1.0,0.8,0.6,0.4,0.2} |

- Edge/flat masks for halo/banding are derived from the **clean** render (frozen), not the damaged one.
- Clamp injected RGB to [0, peak]; record clamping fraction. Realized magnitude (e.g. actual mean hue
  shift in the skin mask, actual overshoot p99) recorded per pair, not just the requested level.
- 6 families × 5 levels × 30 shots = 900 pairs (level 0 shared clean reference per shot).

## 4. Visibility gate (ColorVideoVDP)

- Display: 55-inch 1000-nit PQ at 2 m (matches `loupe_regionmap.py`). Plain CVVDP, not ML variants.
- For each (clean, damaged) pair compute JOD and region-map p99/max (`loupe_regionmap.py` /
  `loupe_visibility_rated.py` path). **Local families** (halo, banding, skin_hue, skin_chroma): Visible :=
  JOD < 9.6. **Global-exposure families** (new_clipping, shadow_crush): CVVDP under-reports global
  exposure/shadow changes (`loupe-visibility-rated.md:33-36`), so gate on **region-map p99 > 0.05** (frozen
  local cutoff, sanity-checked vs identity=0 in preflight), not global JOD, or the visible subset may be
  empty. Record both JOD and region values; do not silently drop invisible pairs — kept and flagged.
- Identity control: clean vs clean must give JOD 10.0 and region map 0 (preflight).

## 5. Measurement and labels

- Run the existing meters (`loupe_meters.py` / `metrics.py` / `loupe_lint.py`) on every pair, unchanged:
  halo, banding (CAMBI), skin_hue_drift, skin_chroma_excess, new_clipping, shadow_crush, plus strength.
- Per-pair record: shot, family, requested level, realized magnitude, clamping fraction, JOD, region
  p99/max, visible flag, every meter value, and the ground-truth label (family, level>0 = damaged).
- No meter threshold is retuned here; the frozen meters-protocol thresholds are used as-is.

## 6. Analysis (aggregates only, frozen)

1. **Visibility monotonicity:** JOD falls (and region p99 rises) with level per family; report the
   level at which each family crosses JOD 9.6 (becomes visible). Identity control JOD 10.
2. **Detection:** per family, the fraction of visible damaged pairs its target meter flags, by level
   (title-bootstrap 95% CI). A meter should detect its own family rising with level.
3. **Specificity:** per meter, the flag rate on clean (level 0) and on the *other* families' visible
   pairs. Cross-family firing is reported (e.g. does skin_hue_drift fire on halo?).
4. **Real-anchor consistency:** the meter flag rates on the 44 usable real renders (false alarms, vs the
   meters-results CIs) and firing on the v10 skin case must not contradict the existing results.
5. **Verdict per meter:** validated-on-synthetic / not-validated / contradicted, with the evidence. No
   promotion to a shipped gate (separate decision).

## 7. Preflight (stop and amend before generating if any fails)

1. Clean-vs-clean: JOD 10.0, region map 0, halo 0, CAMBI 0.
2. Frame alignment: source/render lag-0 correlation criterion of meters Amendment 1 holds per shot.
3. One shot, one family: realized magnitude matches requested level within tolerance (e.g. skin hue
   within 0.5°); injection is deterministic (same seed → same frames).
4. Skin mask coverage recorded per shot; shots with zero skin are excluded from skin families (flagged).
5. Encode round-trip: `codes_to_raw` → `gbrp16le` encode → decode reproduces the clean frame
   (max abs error < 1e-3); guards the planar/interleaved layout of the damaged-render encoder.

## 8. Outputs and acceptance

- `cmake-build-director/loupe-damage/pairs.jsonl` (per-pair records) + `analysis.json` (aggregates) +
  `report.md`. Acceptance: 6 families generated and scored; visibility monotonicity + identity control
  hold; detection/specificity/anchor tables produced; meters unchanged; no new ratings; no shipped change.

## 9. Out of scope

New human ratings; observer certification of any gate; promotion to a shipped constraint; temporal
(pumping) damage — pumping needs in-shot temporal injection, a separate protocol; dark-block/grain
families (add later if the core six validate). Numerical/native conformance of the chroma critic.

## Amendment 1 (mask-scale convention; found before measure)

- Injection masks (`halo_zone`/`ring`, `flat`, `shadow`) are derived at the **203-nit convention**
  (`pq_dec/203`), matching the meters' source-normalized linear scale (source white = 1.0 ≡ 203 nit).
  The first generate used `pq_dec/1000`, which under-detected edges (e.g. w01 `halo_zone` 0 → 104260
  pixels at /203) and shifted the flat/shadow regions off the meter convention. **halo, banding and
  shadow_crush were regenerated** with the corrected masks; skin and new_clipping are mask-scale-
  independent and kept.
- The halo preflight tolerance is **relative** (±50% of injected δ): the realized value is the meter's
  `halo_overshoot_p99` (a distribution statistic ≈0.75×δ), not the raw injected amplitude, so an absolute
  ±1 PQ-code tolerance was inappropriate.
- `new_clipping` realized 0.0 on dark shots is expected (no pixels above the clip threshold); such pairs
  are excluded by the visibility gate, not counted as meter misses.

## Amendment 2 (damaged-render planar layout bug; found during measure, after results seen)

- `codes_to_raw` returned pixel-**interleaved** `(H,W,3)` bytes while `S.encode` writes `gbrp16le`
  (**planar** `(3,H,W)`), scrambling every damaged render. The clean path passes stream planar bytes
  directly and was unaffected. Symptom: all damaged families showed an identical global scramble
  (e.g. brightness1_b07 mean_ratio 0.126 vs clean 1.071, p999 −3.7 vs +0.41, halo_p99 ~228 vs 0)
  independent of the injected distortion.
- Fix: `codes[..., [1,2,0]].transpose(2,0,1)` before `tobytes()` (commit `e284736`); verified by a
  codes→raw→codes round-trip and a new preflight `encode_roundtrip` check (§7.5).
- The first measure's damaged results are **invalid and discarded**: all `generate/*.json`,
  `damaged/*.mp4`, and non-clean `measure/*.json` were deleted; clean measurements kept. Damaged
  renders are regenerated with the fixed encoder and re-measured. No damaged result from the first
  pass is reported. The preflight `global_gate_sanity` did not catch this (a scrambled render still
  differs from clean), which is why the explicit round-trip guard was added.

## Amendment 3 (new_clipping injection inverted + below clean peak; found after results)

- The original injection clamped highlights **down** to `val` (`nits*val/y` for `y>val`), the opposite
  of clipping, and `val`∈{1000,800,600,400} nit sat **above** the clean renders' actual peaks
  (~270–350 nit; only sparse pixels higher). So `hit=y>val` was empty on nearly every shot →
  `near_peak_fraction` never rose → meter never fired (top 0.00). Not a meter-threshold problem.
- Fix (`023d47f`, refined `7d02f8d`): push the **top fraction of pixels by luma up to the 1000-nit clip
  point** via exact rank selection (`k = round(frac·N)`; `argpartition` top-k; `n2[hit] *= PEAK/y[hit]`).
  Levels are clip fractions {0.0005, 0.002, 0.005, 0.01}. `np.clip` to PEAK drops saturated *colored*
  highlights below 995 nit, so realized near_peak ≈ 0.3× frac (L4 median 0.003), not frac; detection
  still grades L1 0.00 → L2 0.07 → L3 0.77 → L4 0.87. Rank selection avoids the plateau over-clip
  of a value threshold (`y >= quantile` pulls in all tied pixels). Added a preflight `clipping_sanity`
  guard (inject on the brightest shot, require near_peak_fraction > 0.001).
- The 120 new_clipping pairs are regenerated + re-measured; other families unchanged. The meter itself
  was anchor-consistent throughout (real false-alarm rate 0.045 matches stored).
- The effective new_clipping renders also trip the skin meters on a few pairs (skin_hue_drift 9/120,
  skin_chroma_excess 3/120) and halo (overshoot p99 up to ~421). These enter the other-family specificity
  denominators: skin_hue_drift cross-talk rose 0.005→0.034 and skin_chroma_excess 0.000→0.010, both still
  ≤0.10, so both skin meters remain validated (no verdict change); halo/banding cross-talk also rose.

## Amendment 4 (bounded halo/banding decoupling; 2026-11-16)

The existing scores and verdicts have already been seen. This is development on the same 30 shots,
not a fresh held-out validation. The recorded scores and original injection families are retained.

- `loupe_damage.flagged` interprets any halo p99 or CAMBI full-reference score greater than zero as
  a flag. The original `loupe-meters-protocol.md` explicitly declares both meters unthresholded.
  Therefore the published cross-family rates describe this zero-threshold research convention,
  not calibrated false-alarm rates at a perceptual boundary.
- `metrics.halo` compares the output against local extrema of the unchanged baseline. A brightness
  shift can leave that envelope without creating ringing. This is a reference mismatch, not proof
  that shadow darkening necessarily creates halos.
- [CAMBI full-reference](https://github.com/Netflix/vmaf/blob/master/resource/doc/cambi.md) is
  `max(0, distorted_score - reference_score)`. The default contrast search spans four 10-bit luma
  levels. A nonzero score is not a classifier for the injected family; severe posterization can
  also leave its supported contrast range. Neither effect proves a codec bug or perceptual defect.
- The injection family identifies the intervention, not every artifact present after processing.
  Clipping may genuinely add edges or contours. Family-specific suppression is not decoupling.
- Do not restore the dropped contour-count gate (`loupe-lint-v2.md` §2), tune on individual titles,
  or infer human validation from unchanged cached lint-anchor rates. No converter/default changes.

The bounded follow-on was tracked in the [archived forward plan](../archive/research/loupe-forward-plan.md): one frozen candidate per meter, one
control stage, and at most one full aggregate comparison. A decisive control failure stops that
candidate; no second design wave or weakened acceptance criterion follows the observed result.
