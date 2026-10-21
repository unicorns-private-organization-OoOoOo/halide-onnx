# Blinded HDR10 A/B review (2026-10-22)

`tools/state_aware/render_ab.py`. Twelve 10-second clips from the locked test titles, each rendered two ways through the native chain:
- **base:** v3 F with the common budget.
- **JD4:** D@4 deband, the joint E rule and v3 F with the common budget.

Output is 1920 wide, HEVC Main10 PQ / BT.2020, with ST 2086 and per-pair MaxCLL/MaxFALL SEI. Labels were randomised per clip. The reviewer scored on an HDR display (mpv gpu-next, Windows HDR) before unblinding.

| Clip | Reviewer's pick | Pick was | Reviewer's note |
|---|---|---|---|
| Barbie Full Trailer 44 s | B | base | B more detailed, very subtle |
| Barbie Full Trailer 102 s | B | **JD4** | B sharper; A blurrier |
| Barbie Teaser 27 s | B | **JD4** | more detail, expression in the cheeks |
| Barbie Teaser 65 s | B | **JD4** | more detail |
| Barbie Trailer 17 s | A | **JD4** | better hair definition, almost the same |
| Barbie Trailer 43 s | A | **JD4** | more detail in the hair |
| Alien 29 s | B | **JD4** | sharper, more blockiness |
| Alien 52 s | A | **JD4** | about the same, more detail |
| Alien 72 s | A | **JD4** | much more granular; sharper looks nicer; dark-scene blockiness increases |
| The Odyssey 43 s | A | **JD4** | about the same, maybe sharper clouds |
| VisionQuest 50 s | B | **JD4** | almost the same, more detail in the milk text |
| VisionQuest 65 s | B | **JD4** | almost the same, more detail |

## Result
- **JD4 was chosen as the more detailed or preferred version in 11 of 12 pairs.** A one-sided sign test against 50 % gives p ≈ 0.003.
- The one miss (Barbie Full Trailer 44 s) was flagged as very subtle.
- The reviewer's notes describe detail and sharpness. Where a quality judgement was given, the sharper version was preferred ("the sharper ones look nicer").
- **A consistent negative:** in dark Alien scenes, JD4 increases visible grain and compression blockiness, especially when the reviewer tone-mapped to inspect. This matches the temporal finding that E amplifies grain (output flicker +10–15 % over F), and the JD4 rule has no noise- or compression-aware term in shadows.

## Follow-up
- **Shadow guard for E:** a noise- and compression-aware attenuation of JD4's gain in dark, flat or blocky regions. Inputs would be the local grain sigma (already computed by the Dg path) and blockiness on the 8×8 DCT grid. Its own metric would be compression-artifact amplification in shadows, against JD4, at matched detail elsewhere.
- Repeat a short A/B on dark-heavy clips after the guard.
