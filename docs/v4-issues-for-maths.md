# Observed issues and side effects for v4 (formation maths)

Collected from the state-aware work: blind HDR10 A/B reviews by the user, plus our measurements.

**Context: the chain under test is native v3 formation, without path-to-white.**
- Halide `state_aware/generators/sa_formation.cpp`: `W y + A y^5` tone, LUT hue hold, skin dip, 8th-power allocation, common budget `B = 1.1·203·mean(y0)`, then projection. `look` (default 1.25) is exposed as a runtime input.
- The v3.0.2 research path-to-white (`maths/experiments/v3_reference/path_to_white.py`, default off) is **not** in the native chain.

Clip references are trailer files under `G:\trailers\`, with start times in seconds. Review clips are in `G:\state-aware\calib{,2,3}\` with keys in each `key.json`. User picks are in `G:\state-aware\director\preferences.jsonl` (29 rows).

## 1. Raising `look` lifts shadows / black level
- **Seen:** calib2 pair01 (Spider-Verse 12.88 s, 1.25 vs 1.4): "the 1.25 side has deeper blacks/shadows". calib3 pair03 (Spider-Verse 102.83 s, 1.25 vs 1.5): "1.5 brighter, more lifted; 1.25 deeper shadows".
- **Expected:** look should change chroma allocation, not the black floor.
- **Hypothesis [INFERENCE]:**
  - Chroma expansion raises the max channel in dark coloured pixels. Through the PQ encode and the projection, that reads as lifted shadows.
  - The mean-luminance budget is hit exactly at higher looks (apl_ratio 1.10000 at 1.4 and 1.55), so the projection may redistribute.
  - To verify: shadow-band (Y < 5 nit) luminance and max-channel at look 1.25 vs 1.5, per pixel.

## 2. Raising `look` pulls near-whites towards the scene's dominant colour
- **Seen:** calib3 pair05 (A Minecraft Movie 80.5 s, 1.25 vs 1.5): "whites shift into yellow or whatever the dominant colour is". calib2 pair02 (Hunger Games 17.27 s): the 1.25 side reads "more white-pathed"; 1.4 has more saturated yellows.
- **Likely cause:** no path-to-white or white protection in the native chain. Near-neutral highlights receive the same chroma expansion as coloured pixels.
- **Ask:** should v4 include path-to-white (v3.0.2) by default, and how should it interact with `look`?

## 3. Skin cooks: too orange / too saturated, even at the default
- **Seen:**
  - calib3 pair09 (Civil War 19.52 s, opening shot): skin "orange, extremely cooked" at 1.5, and still cooked at 1.25.
  - calib2 pair05 (Civil War 12.8 s): 1.4 "pushes skin harder".
  - calib3 pair04 (Nocturne 75.28 s): brown skin goes "deeper/more saturated" at 1.5.
  - calib3 pair11 (Oppenheimer 33.5 s): 1.25 "much better on skin".
  - calib3 pair05: "skin much more pushed" at 1.5.
- **Current mechanism:** the hue-based skin gate (`dskin`) dips the look request. It does not hold enough, and it does nothing about skin that is already hot in the SDR source.
- **Ask:** a stronger skin chroma cap, possibly relative to the source skin chroma, and a hue pull towards the skin line rather than only a dip in the expansion. A calibration round of 1.25 vs 1.1 on skin is in progress (`calib4`) and will quantify how far below default the user wants skin.

## 4. Saturated production design: the default can overshoot
- **Seen:** Barbie Full Trailer 44.56 s: the user marginally preferred look 1.15 over 1.25. 5.1% of pixels were outside BT.709 at 1.25, vs 0.9% at 1.15.
- Elsewhere 1.25 is preferred: look 1.0 lost 3/3 as "pale".
- **Ask:** should expansion scale down with how much of the frame is already near the BT.709 boundary (a gamut-occupancy-aware look)?

## 5. Skies and pastels
- **Seen:** calib3 pair10 (Hunger Games 71.03 s): 1.25 preferred for "paler, better colour in skies". calib3 pair04: walls take on "pastel cyan/teal" at 1.5.
- **Ask:** protect low-chroma, high-lightness regions (sky, pastel walls) from hue drift and over-expansion.

## 6. Hue stability under `look`
- **Measured (native, 15 frames, vs 1.25):** weighted hue-direction change p95 0.74° at 1.4 and 0.85° at 1.55, max 4.23°. Nothing went outside BT.2020.
- Small on average, but the max is visible on some pixels. Hue-hold softness may need tuning together with item 3.

## 7. Temporal (F-only)
- **Measured:** F causes small brightness pumping between frames (`docs/state-aware-execution/results-m4-temporal.md`). JD4's E stage amplifies grain flicker by 10–15%, but that comes from E, not formation.
- **Ask:** a shot-stable formation state (per-shot white and statistics) so `look`/budget decisions don't pump within a shot.

## 8. What the user likes (constraints to keep)
- Default look ≈ 1.25 is the preferred level overall. Higher was preferred only once (Spider-Verse 77.75 s at 1.55).
- Look 1.0 (no expansion) reads as pale and is rejected.
- Detail at JD4 strength is preferred. Less lost 2/3; 1.3× was invisible.

## Not formation (for completeness)
- JD4's detail stage sharpens source compression-block edges in dark areas: edge-pixel high-frequency gain is 1.22–1.25 vs 1.00 for base, on Alien: Romulus 29 s and 72 s. That's a detail-stage issue, not v3.

## v4 review (v4review2, 13 blind pairs, maths dbf0869)
- **Whites (#25):** v4 preferred on 5 pairs (Minecraft 80.5 @1.25 and @1.5 (weak), HG 71.03 @1.25, Nocturne 75.28 @1.25 and @1.5, including "skin looks better"). v3 weakly preferred once (HG 17.27 @1.5).
- **Shadows (#24):** at look 1.5 v4 keeps deeper shadows on both Spider-Verse clips. The trade-off the user noticed: v3 has "more colour pump", because the taper withholds the look increment in darks. Accepted.
- **For v4.0.1, HG 71.03 @1.5:** the user prefers v4 ("much cleaner whites"), but finds it "fairly washed towards white" and "pushed", e.g. cyan on a shirt pushed into the shadows. Worth checking the PTW pull and the premap in mid/dark chromatic clothing near a cool scene white.
- **Spider-Verse 12.88 @1.25:** v4 is lighter, with less chroma in the sunrise/sunset on the left. The user rates it "just different", not worse. Warm low-sun regions get some PTW pull; monitor.
