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
| C1 Skin | Civil War 19.52 "orange, extremely cooked" at 1.5 and at 1.25; Civil War 12.8 "pushes skin harder" at 1.4; Nocturne 75.28 brown skin "deeper/more saturated" at 1.5; Oppenheimer 33.5 "much better on skin" at 1.25 | face-anchored skin | chroma gain (median, worst 16×16 block median), absolute chroma, signed hue shift | source |
| C2 Near-white tint | Minecraft 80.5 "whites shift into yellow or whatever the dominant colour is" at 1.5; Hunger Games 71.03 at 1.5 "fairly washed towards white" with v4.0.1 | bright near-neutral pixels | chromatic ΔE_ITP (median, p95), signed along the frame's dominant hue | source |
| C3 Pastel and sky | Hunger Games 71.03 "paler, better colour in skies" at 1.25; Nocturne 75.28 walls "pastel cyan/teal" at 1.5 | low-chroma, high-lightness pixels (`skyPastelWeight`) | chroma gain (median, p95), absolute chroma, \|hue shift\| p95 | source |
| C4 Gamut occupancy | Barbie 44.56: 1.15 marginally preferred to 1.25; 5.1% of pixels outside BT.709 at 1.25 against 0.9% at 1.15 | lit delivered pixels | fraction outside BT.709 and P3 | absolute |
| C5 Shadow lift | Spider-Verse 102.83 "1.5 brighter, more lifted; 1.25 deeper shadows"; Spider-Verse 12.88 deeper at 1.25 than 1.4 | source Y 0.05–5 nits | luminance and max-channel ratio | source |
| C6 Hue stability | p95 hue-direction change 0.74° at 1.4 and 0.85° at 1.55 against 1.25, max 4.23° (measured) | chromatic, near-neutral excluded | chroma-weighted \|hue shift\| p50, p95, p99 | source |
| C7 Paleness | look 1.0 lost 3/3 as "pale" | chromatic pixels | chroma gain, median and p05 | source |
| C8 Temporal | within-shot pumping (v4-issues §7); per-shot switching between shots of one scene | C1, C2 and chromatic masks | within-shot range of per-sample medians; control change across similar consecutive shots once controls vary | within shot |

Hunger Games' review trailer carries no transfer tag, so the native pipeline cannot render it; its judged renders are
measured like the rest.
The PTW caveat from the v4 review, cyan clothing pushed into shadows near a cool scene white, belongs under C3 and C6
for mid-tone chromatic pixels; it needs its own mask if calibration shows it separately.

## Measurement

Implemented in `tools/state_aware/colour_gates.py`, at Loupe's 480-pixel width.

- Frames: source and delivered frames decoded by `loupe.decode_frames` (lanczos, full chroma interpolation), the SDR
  side at gamma 2.4 with 203-nit white, as the renderer reads it. Review windows: 12 samples, every 12th frame of
  the 6-second clip. Deliveries: every 12th frame, grouped into shots by the plan's cut flags.
- Colour space: ICtCp (BT.2100, `loupe.rgb_to_ictcp`). Chroma is the CtCp norm; tint is the chromatic ΔE_ITP,
  720·|(½ΔCt, ΔCp)|.
- Masks, fixed from the source across all candidates:
  - skin: YuNet faces at the frame's aspect, grown by a quarter face to each side and above and half a face below,
    intersected with Loupe lint's YCbCr skin box, chroma above 0.004 and I above 0.05;
  - near-white: source chroma below 0.03 and Y at least the frame's 90th percentile and 10 nits;
  - pastel: the renderer's `skyPastelWeight` on the source at least 0.5, skin excluded;
  - shadow: source Y between 0.05 and 5 nits;
  - chromatic: source chroma at least 0.02 and Y above 1 nit, skin excluded; near-neutral pixels carry no hue;
  - gamut: delivered pixels of at least 1 nit, with the minimum BT.709 or P3 channel below −1e-4·Y counted outside.
- Aggregation: median and p95 over mask pixels (hue weighted by source chroma), worst 16×16 block median for skin,
  mask pixel counts, "not applicable" below 200 pixels, and the within-shot range of per-sample medians.
- Validity: a log-luma correlation between source and delivery on every non-flat sample.

## Coupling with amplitude

Brightness does not change hue: per-shot median hue change 0.00° (−0.11° to +0.12°) between 1.1/700 and 1.6/1500
([colour faithfulness](loupe-colour-faithfulness.md)). PTW's white target and ceiling clipping do follow the
amplitude (RC-v1 colour report). The colour controls are therefore chosen per shot first; the RC-v1 guard rule then
sets the per-frame amplitude under them, and the gates measure the delivered frames. The RC-v1 guard qualification
covers 1.25 and on at 0.25 only; other colour settings need its gates rerun.

## Target structure (proposal)

Calibration result (2026-11-26, [results](colour-gates-calibration.md)): no single gate threshold reproduces the
user's per-shot slider choices. T1 can bound gross defects but cannot deliver per-shot colour preference; the user
decides the target (D2).

- T1, exact rule mirroring RC-v1: per shot, the highest chroma on a lattice up to the user's request
  at which no over-direction gate (C1–C6) fires. PTW strength per shot, up to the user's maximum, brings near-white
  chromaticity closest to the source (C2), taking the lowest strength on ties. The rule only lowers and never raises
  chroma above the request.
- T2: a learned model trained to T1 targets, only if T1's per-shot search costs too much at runtime.
- T3: fixed controls, with the gates report-only.

## Calibration (informs the user's thresholds; no fitting)

- P1, judged renders: the stored renders of every non-control, non-credit blind pair (53: calib, calib2, calib3,
  calib5, v4review2 and the Barbie review), each side measured against its source window. calib2 and calib3 are v3
  without PTW; calib5 and the v4 sides of v4review2 ran PTW at the legacy look-coupled strength
  `clip(0.25 + 2(look − 1.25), 0, 1)`, so their whites reflect both controls. A current-renderer settings grid stays
  available if the judged renders leave gaps.
- P2, the five RC-v1 qualification runs at 1.25 and 0.25: per-shot distributions, to see how often each candidate
  threshold would act.

## Engineering prerequisites

- E1: the measurement tool, reusing `loupe` decoding, ICtCp and YuNet and `loupe_lint`'s skin box and block medians.
- E2: per-shot colour controls in the renderer: plan fields, per-frame `look` and PTW strength inputs, and
  observation keys. Needed before any per-shot controller is qualified; P1 and P2 run on per-run settings.
- E3: native versus reference parity above a request of 1.3.

## Decisions owed by the user

- D1: the gate inventory C1–C8.
- D2: the target structure (T1 recommended).
- D3: whether chroma may rise above the user's request (T1 lowers only).
- D4: thresholds per gate, after P1 and P2.
- D5: which gates become hard gates for qualification and which stay report-only.
