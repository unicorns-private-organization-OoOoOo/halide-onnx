# Colour gates for per-shot Chroma Expansion and Path to White

Status (2026-11-26): design. Measurements are report-only. No threshold is set and no gate is approved.

## Goal and scope

User requirement (2026-11-26): the model controls Chroma Expansion (`look` 1.00–1.50) and Path to White (on/off,
strength 0–1) per shot, not only the amplitude. RC-v1 holds them at 1.25 and on at 0.25, with shadow, sky/pastel and
skin protections on, and its gates measure luminance only. These gates would qualify any per-shot colour controller;
the RC-v1 guard rule keeps the per-frame amplitude.

Principles:

- Selective vividness that keeps the grade ([PsychoV30 review](psychov30-review.md)). Expansion is intended; the named
  defects below and renderer-added hue errors are not.
- No preference fitting. The user's verdicts define defect classes and inform the user's thresholds; they are never
  targets.
- Thresholds are the user's. Until set, every gate is a report-only measurement.
- Measure native float BT.2020 nits on masks fixed from the source. Report denominators, and report ordinary
  populations and tails separately; never shrink a mask to hide a loss.

## What the controls do (native v4)

- Chroma request (`sa_formation_v4.cpp`): per pixel, the request `look` is dipped on the skin line, scaled by PTW's
  handoff, tapered in shadows (only above 1.25), reduced by the sky/pastel protect (`1 − 0.6·protect`) and by the
  face-gated skin look (`1 − 0.86·face·skin`). It is hue-held through the LUT (`theta`, `kappa`) and allocated within
  the display peak (8th-power allocation, `clamp(tone·(1 + cc·z), 0, P)`).
- Path to White (`sa_ptw.cpp`): pulls tinted highlights toward a D65 white of 182.7 nits in an opponent space.
  Strength shrinks the tint goal; light, cast and sky/pastel gates limit it. A held per-shot scene white drives it
  (EMA, reset at cuts, held on flashes).
- Granularity: `look`, PTW on/off and strength, shadow, sky and skin look are per run. Only endpoint and detail vary
  per frame. No per-frame colour diagnostics exist.
- Parity: the native hue-hold clamp (`hTheta` up to 1.2) departs from the reference above a request of about 1.3.

## Defect inventory

Every defect comes from the user's blind A/B verdicts in [v4-issues-for-maths.md](../v4-issues-for-maths.md).
Times are source seconds.

| Gate | Defect, in the user's words | Mask (from the source) | Measure | Reference |
|---|---|---|---|---|
| C1 Skin | Civil War 19.52 "orange, extremely cooked" at 1.5 and at 1.25; Civil War 12.8 "pushes skin harder" at 1.4; Nocturne 75.28 brown skin "deeper/more saturated" at 1.5; Oppenheimer 33.5 "much better on skin" at 1.25 | face-anchored skin | ICtCp chroma ratio (median, worst 16×16 block median) and signed hue shift toward orange | source |
| C2 Near-white tint | Minecraft 80.5 "whites shift into yellow or whatever the dominant colour is" at 1.5; Hunger Games 71.03 at 1.5 "fairly washed towards white" with v4.0.1 | bright near-neutral pixels | chromatic distance from the source, signed along the frame's dominant hue (tint versus washed) | source |
| C3 Pastel and sky | Hunger Games 71.03 "paler, better colour in skies" at 1.25; Nocturne 75.28 walls "pastel cyan/teal" at 1.5 | low-chroma, high-lightness pixels (`skyPastelWeight`) | ICtCp chroma ratio and hue shift, median and p95 | source |
| C4 Gamut occupancy | Barbie 44.56: 1.15 marginally preferred to 1.25; 5.1% of pixels outside BT.709 at 1.25 against 0.9% at 1.15 | chromatic pixels | fraction outside BT.709 and P3, beside the source's | absolute |
| C5 Shadow lift | Spider-Verse 102.83 "1.5 brighter, more lifted; 1.25 deeper shadows"; Spider-Verse 12.88 deeper at 1.25 than 1.4 | source Y below 5 nits | luminance and max-channel lift | look 1.0, PTW off |
| C6 Hue stability | p95 hue-direction change 0.74° at 1.4 and 0.85° at 1.55 against 1.25, max 4.23° (measured) | chromatic, near-neutral excluded | chroma-weighted hue shift p95 and severe-tail count | look 1.0, PTW off |
| C7 Paleness | look 1.0 lost 3/3 as "pale" | chromatic pixels | median ICtCp chroma ratio | source |
| C8 Temporal | within-shot pumping (v4-issues §7); per-shot switching between shots of one scene | stable source regions; shot pairs | within-shot change of C1–C4 measures; control change across consecutive similar shots | previous frame or shot |

Hunger Games carries no transfer tag and stays outside the pipeline, so its verdicts cannot be measured there.
The PTW caveat from the v4 review, cyan clothing pushed into shadows near a cool scene white, belongs under C3 and C6
for mid-tone chromatic pixels; it needs its own mask if calibration shows it separately.

## Measurement

- Frames: the captured source `x0` (BT.2020 linear, 203 nits = 1) and the delivered frame decoded with explicit-left
  siting (`rc_teacher_pilot.score`). Under delivery option A these are exactly the frames handed back.
- Colour spaces: ICtCp (BT.2100, as in `loupe.rgb_to_ictcp` and `loupe_lint.ictcp`) for chroma and hue; CIE u′v′
  for gamut and near-white, as in `metrics.chroma_hue` and the RC-v1 colour report.
- Masks, fixed from the source across all candidates: skin (`loupe_lint.face_boxes` and `skin_mask`), near-white
  (source ICtCp chroma below 0.01 with I above the 0.5 × 203-nit level), pastel (`skyPastelWeight` on the source),
  shadow (source Y below 5 nits), chromatic (source chroma at least 0.02; near-neutral pixels are excluded from hue).
- Aggregation per shot (RC cut flags) over captured frames: median and p95 over mask pixels, worst 16×16 block
  median, mask pixel count, and a minimum mask size below which the gate reports "not applicable".

## Coupling with amplitude

Brightness does not change hue: per-shot median hue change 0.00° (−0.11° to +0.12°) between 1.1/700 and 1.6/1500
([colour faithfulness](loupe-colour-faithfulness.md)). PTW's white target and ceiling clipping do follow the
amplitude (RC-v1 colour report). The colour controls are therefore chosen per shot first; the RC-v1 guard rule then
sets the per-frame amplitude under them, and the gates measure the delivered frames. The RC-v1 guard qualification
covers 1.25 and on at 0.25 only; other colour settings need its gates rerun.

## Target structure (proposal)

- T1, exact rule mirroring RC-v1 (recommended): per shot, the highest chroma on a lattice up to the user's request
  at which no over-direction gate (C1–C6) fires. PTW strength per shot, up to the user's maximum, brings near-white
  chromaticity closest to the source (C2), taking the lowest strength on ties. The rule only lowers and never raises
  chroma above the request.
- T2: a learned model trained to T1 targets, only if T1's per-shot search costs too much at runtime.
- T3: fixed controls, with the gates report-only.

## Calibration (informs the user's thresholds; no fitting)

- P1, verdict moments: Spider-Verse 12.88, 77.75 and 102.83; Minecraft 80.5; Civil War 12.8 and 19.52; Nocturne 75.28;
  Oppenheimer 33.5; Barbie 44.56. Two-second windows under RC-v1 amplitude at H1000. Chroma 1.0, 1.15, 1.25, 1.4 and
  1.5 with PTW on at 0.25. PTW off, 0.25, 0.5 and 1.0 at chroma 1.25 and 1.5. Report every gate at every verdict's
  settings.
- P2, the five RC-v1 qualification runs at 1.25 and 0.25: per-shot distributions, to see how often each candidate
  threshold would act.

## Engineering prerequisites

- E1: the measurement tool, reusing `loupe`, `loupe_lint`, `metrics` and the `rc_teacher_pilot` capture and decoder.
- E2: per-shot colour controls in the renderer: plan fields, per-frame `look` and PTW strength inputs, and
  observation keys. Needed before any per-shot controller is qualified; P1 and P2 run on per-run settings.
- E3: native versus reference parity above a request of 1.3.

## Decisions owed by the user

- D1: the gate inventory C1–C8.
- D2: the target structure (T1 recommended).
- D3: whether chroma may rise above the user's request (T1 lowers only).
- D4: thresholds per gate, after P1 and P2.
- D5: which gates become hard gates for qualification and which stay report-only.
