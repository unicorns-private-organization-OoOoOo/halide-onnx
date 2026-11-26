# Colour gates calibration

Status (2026-11-26): report-only measurements. No threshold is set and no gate is approved. Design and measure
definitions: [colour-gates-design.md](colour-gates-design.md). Tool: `tools/state_aware/colour_gates.py`.

## Data

| Set | What | Engines | Result file (`G:/scene-director-artifacts/colour-gates/`) |
|---|---|---|---|
| P1 | 53 judged blind pairs with stored renders: calib5 15, v4review2 12, calib3 11, calib 7, calib2 7, Barbie review 1. Controls and calib5's four credit attention checks excluded | calib2/calib3: v3, no PTW. calib5 and the v4 sides of v4review2: v4, PTW strength coupled to look, `clip(0.25 + 2(look − 1.25), 0, 1)`. Barbie: JD4 1.25 against SD 1.15 | `judged.json`, sha256 `afa37fa15fe1cac76f6b8f0e84786719637e2a81c220fe3f47a806b6e5561fb8` |

Each side is measured against its original SDR window on 12 samples (every 12th frame of the 6-second clip). Source
and render correlate at 0.98 or better in log luma on every pair except the Barbie review (0.60). Its
source-relative measures are unverified; its gamut share is computed on the render alone.

The first pass exposed coverage faults, fixed before these results and not tuned to any verdict:
- Loupe's YuNet call squashed scope frames to 640×640 and found no face in F1 or Quiet Place.
- The near-white mask's absolute 101.5-nit bound was empty on four of five white-flagged calib5 films.
- The gamut share counted dark pixels (87% on John Wick).
- A black fade-in frame read as misalignment.

The first-pass results are kept as `judged-v1.json`.

## P1: judged pairs

Pairs with a valid measure (mask of at least 200 pixels): skin 38, near-white 50, pastel 35, shadow, hue and
chroma 53.

### Direction within pairs

34 pairs carry an explicit pick. 24 of them differ only in look: the lower look won 13, the higher 11. The higher
look won the three 1.0-against-1.25 pairs, Spider-Verse 77.75 at 1.55, and Dunkirk, Oppenheimer, F1, Quiet Place,
Dune: Part Two, Ford v Ferrari and Dune 2021 in calib5.

Where the user named the defect, the picked side has the lower measure in:
- Skin (chroma gain), 8 of 11. The exceptions are F1, Quiet Place and Ford v Ferrari, where the user wanted more
  saturated skin.
- Whites (near-white tint), 9 of 12. The exceptions are Dunkirk and Oppenheimer 6584, where whites improved with
  stronger PTW, and one weak v3 pick (Hunger Games 17.27).
- Shadows (max-channel lift), 2 of 2, and pastels, 1 of 1.

### Accepted and rejected values overlap

| Measure | Pairs | Picked side lower | Highest picked value | Lowest rejected higher-look value | Picked values above it |
|---|---:|---:|---:|---:|---:|
| skin chroma gain | 26 | 17 | 1.58 | 1.22 | 19 |
| skin chroma | 26 | 16 | 0.174 | 0.0596 | 25 |
| near-white tint (ΔE_ITP) | 32 | 20 | 6.56 | 1.04 | 29 |
| pastel chroma gain | 24 | 17 | 1.57 | 1.13 | 21 |
| lit share outside BT.709 | 34 | 19 | 0.865 | 0.0213 | 27 |
| shadow max-channel ratio | 34 | 21 | 1.27 | 1.01 | 30 |
| chromatic chroma gain | 34 | 22 | 1.39 | 1.16 | 29 |
| chroma-weighted \|hue shift\| p95 (°) | 34 | 18 | 26.5 | 5.33 | 30 |

Every measure orders the pick only 50–65% of the time across all directional pairs. A threshold low enough to
catch the rejected sides would act on most picked sides. Only values above every picked side contradict no
verdict, and the sides there are almost all v3 at 1.5:
- skin gain above 1.58: Oppenheimer 33.5 and Nocturne 75.28;
- near-white tint above 6.56: six v3 1.5 sides and Spider-Verse 12.88 v4 at 1.5;
- shadow max-channel above 1.27: three Spider-Verse v3 1.5 sides.

### Occupancy does not explain the direction

The lit share outside BT.709 at the lower look splits the 24 look-only pairs well: at 2.3% or less the higher look
won 10 of 12, at 3.7% or more the lower look won 11 of 12, and within calib5 the split holds for 11 of 13. It fails
at the clip level:
- Barbie, which wanted 1.15, sits at 6.95% at 1.25, below Oppenheimer 33.5 (7.6%), Hunger Games 71.03 (8.9%),
  Nocturne 9.05 (14.8%) and Minecraft 80.5 (23.2%), all of which kept 1.25 against a higher look.
- Spider-Verse 77.75 wanted 1.55 at 48.4%.
- The split is confounded by round: the low side is mostly v4 films and 1.0-against-1.25 checks, the high side
  mostly v3 trailers.

This repeats the maths side's result for source occupancy (`ext/maths/docs/v4/04_GAMUT_OCCUPANCY_LOOK.md`,
disabled 2026-10-26) on post-formation occupancy with the calib5 films included.

### PTW is confounded with look in the v4 rounds

calib5 and v4review2 coupled PTW strength to look. The signed near-white measure shows the pull away from the
dominant colour:
- Dunkirk at 1.45 with PTW 0.65 moved whites 5.2 ΔE_ITP away and won for "no colour cast".
- Hereditary at 1.35 with PTW 0.45 moved them 1.8 away and lost.
- Silo at 1.45 with PTW 0.65 moved them 4.1 away and lost.

PTW strength needs its own judged evidence, decoupled from look.

## P2: RC-v1 deliveries at chroma 1.25 and PTW 0.25

The five native qualification deliveries (`rc-v1/qualification-native`: Dune: Part Two, A Quiet Place: Day One,
The Cat in the Hat, The End of Oak Street at amount 1.0 and 0.5), every 12th frame, grouped into 221 shots by the
plan's cut flags (1,172 samples). `delivered.json`, sha256
`af40a58c9aea4a812106350d807559176f085d65b50bab9e444c02e8a915433f`. Source and delivery correlate at 0.905 or
better on every shot.

| Measure | Shots measurable | Median | p90 | Max | Shots above the highest P1 picked value |
|---|---:|---:|---:|---:|---:|
| skin chroma gain | 71 | 1.26 | 1.30 | 1.35 | 0 (1.58) |
| skin chroma | 71 | 0.093 | 0.178 | 0.237 | 8 (0.174) |
| near-white tint (ΔE_ITP) | 184 | 1.30 | 2.47 | 5.89 | 0 (6.56) |
| pastel chroma gain | 136 | 1.16 | 1.21 | 2.40 | 1 (1.57) |
| lit share outside BT.709 | 221 | 0.048 | 0.555 | 1.0 | 9 (0.865) |
| lit share outside P3 | 221 | 0.0001 | 0.034 | 0.857 | — |
| shadow max-channel ratio | 196 | 1.06 | 1.14 | 1.22 | 0 (1.27) |
| chroma-weighted \|hue shift\| p95 (°) | 200 | 2.43 | 4.46 | 11.9 | 0 (26.5) |
| chromatic chroma gain | 200 | 1.24 | 1.29 | 1.43 | 2 (1.39) |
| within-shot range, skin gain | 49 | 0.030 | 0.183 | 0.47 | — |
| within-shot range, chromatic gain | 157 | 0.013 | 0.161 | 0.58 | — |
| within-shot range, near-white tint | 137 | 0.28 | 2.45 | 4.14 | — |

RC-v1 at its fixed colour stays inside the user's picked envelope on skin gain, whites, shadows and hue. The shots
above it are:
- skin chroma: faces already saturated in the source (source skin chroma 0.144–0.197 against a typical 0.085,
  gains 1.19–1.28; Quiet Place and The Cat in the Hat);
- lit share outside BT.709: monochrome-saturated shots, mostly Dune's orange sky and desert;
- pastel gain: Dune's first shot, the green MPA rating card;
- chromatic gain: The Cat in the Hat, frames 3048 and 3204.

Within-shot ranges are report-only: a median taken over moving content changes with it, so they bound pumping
rather than measure it.

## Slider session 1: absolute per-shot choices

20 film shots, each rendered at seven looks from 1.0 to 1.6 (v4 `D>J>V`, PTW coupled to look: 0 up to 1.125,
0.95 at 1.6). The user accepted one level per shot in a normal room. `slider.json`, sha256
`faa9bdbd723a72d70cb3535ecf2ca898046ec58eb13efaf9ae73c5ae1e1d4bfd`. Source and render correlate at 0.885 or
better.

Chosen levels:
- 1.0 four times, each marked "at most";
- 1.1 eight times, 1.2 twice;
- 1.3 four times, 1.4 twice.

The median is 1.1: 14 of 20 shots sit below the 1.25 default. Choices differ within one title: F1 1.1 and 1.3,
Drive 1.2 and 1.0, Black Panther 1.1 and 1.2.

Retest 1 ([results-retest1.md](results-retest1.md), same renders and viewer) showed ten of these shots again blind
and added twelve shots from six unrated films. The new shots were picked at 1.3 eight times (median 1.3). Over all 32
absolute choices the median is 1.2: 17 below the default and 15 above. The ten repeats moved by 0.090 on average,
the pre-registered "not learnable per shot" reading. Without the one repeat the user recognised, the figure is 0.067,
which is inconclusive.

The test: a lower-only rule with one threshold X on one measure returns the chosen level from a 1.6 request only if
the measure is at most X at the chosen level and above X at every higher level. Each shot bounds X to an interval;
the "at most" choices bound it from above only.

| Measure | Shots measurable | Common threshold | Fewest shots wrong at any threshold |
|---|---:|---|---:|
| skin chroma gain | 12 | none | 14 |
| skin chroma | 12 | none | 16 |
| skin worst-block gain | 12 | none | 14 |
| skin hue shift | 12 | none | 14 |
| near-white tint, median | 12 | none | 14 |
| near-white tint, p95 | 12 | none | 14 |
| pastel chroma gain | 7 | none | 16 |
| pastel chroma | 7 | none | 18 |
| lit share outside BT.709 | 20 | none | 13 |
| lit share outside P3 | 20 | none | 14 |
| shadow max-channel ratio | 20 | none | 11 |
| chromatic chroma gain, median | 20 | none | 11 |
| chromatic chroma gain, p05 | 20 | none | 16 |
| chroma-weighted \|hue shift\| p95 | 20 | none | 9 |

Shots without the measure's mask count as wrong: one gate cannot fire there. The values at the chosen level and
one step above overlap across shots:

| Measure | At the chosen level | One step above | Chosen values above another shot's next step |
|---|---|---|---:|
| chromatic chroma gain | 1.03–1.31 | 1.07–1.31 | 11 of 16 |
| skin chroma gain | 1.05–1.49 | 1.10–1.62 | 6 of 11 |
| near-white tint | 0.72–5.76 | 1.12–6.88 | 6 of 9 |
| lit share outside BT.709 | 0.021–0.817 | 0.006–0.905 | 16 of 16 |
| shadow max-channel ratio | 1.00–1.09 | 1.00–1.09 | 14 of 16 |
| chroma-weighted \|hue shift\| p95 | 3.7–21° | 3.7–21° | 16 of 16 |

## Findings

1. The measures are sound instruments. The masks cover the review set and RC-v1 output, source and render stay
   aligned, and within pairs the measures follow the defects the user named: skin 8 of 11, whites 9 of 12,
   shadows 2 of 2.
2. They do not encode the user's per-shot choice:
   - no single-measure threshold reproduces the slider choices (the best still misplaces 9 of 20 shots);
   - none separates picked from rejected pair sides;
   - neither source nor post-formation gamut occupancy does.
3. The per-shot requirement is real and large. Absolute choices on films span 1.0 to 1.4 and differ between shots
   of one title. Slider 1's films centre on 1.1 and retest 1's new films on 1.3. Whether the picks repeat is
   unsettled: about ten repeats could not decide it. In the v3 trailer rounds 1.25 usually beat 1.4 to 1.55.
4. RC-v1 at its fixed 1.25 and PTW 0.25 stays inside the user's picked envelope on skin gain, whites, shadows and
   hue on every measured shot.
5. Every v4 round, the slider session included, coupled PTW strength to look, so no evidence yet isolates PTW.

A lower-only rule driven by these gates (design T1) therefore cannot deliver per-shot colour that matches the
user's choices. With bounds that contradict no verdict it acts on almost nothing, and per-shot colour stays at the
request.

## Decisions

- D2, decided 2026-11-26: (b), preference-informed per-shot colour. Targets come from the user's absolute
  per-shot choices, slider-style, evaluated on held-out titles. This reverses the no-fitting rule for colour only.
  Rejected alternatives:
  - (a) defect bounds only, which leaves per-shot colour effectively fixed;
  - (c) a user rule on these measures.
- Evidence before any fit: slider session 2 ([protocol](slider2-protocol.md)) with chroma and PTW strength set
  independently on six colour-unjudged films, and blind repeats a sitting apart. Any fit is pre-registered
  separately, with leave-one-title-out evaluation against the constant predictor.
- Still owed:
  - D1, gate inventory: C1–C8 as report-only instruments and, if wanted, gross-defect bounds. No measure can drive
    per-shot choice on its own.
  - D5, which bounds become hard gates and which stay report-only. Under (b), targets replace thresholds (D4).
  - The default: the pooled absolute median is 1.2 against 1.25 (slider 1 1.1, retest 1 new films 1.3).
