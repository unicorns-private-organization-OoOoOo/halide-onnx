# Film shots + calib5

Sampler: `tools/state_aware/sample_film_shots.py`. Manifest: `G:/state-aware/sd-labels-films/manifest.json`
(354 shots; config order D>J>V, sample_every 6, looks [1.1, 1.25, 1.5]).
Sample wall time: 2165 s + resumable re-run (only 12 new Spider-Verse shots measured). Render wall time: 713 s.

## Shots per title (weight)

Train films x12 @1.0: A.Quiet.Place.Day.One, Black.Panther, Drive, Dune.2021, Dune.Part.Two,
Dunkirk, F1, Ford.v.Ferrari, Hereditary, John.Wick, Mad.Max.Fury.Road, Oppenheimer,
The.Matrix, The.Matrix.Reloaded, The.Matrix.Revolutions, Grand.Budapest.Hotel (16x12=192)
plus Spider-Verse x12 @1.0 (train; first animation feature alongside validation's Inside.Out.2).
Validation x12 @1.0: Blade.Runner.2049 (dark), Inside.Out.2 (animation), Wonka (skin_heavy) (36).
Silo S01: 10 episodes x6 = 60 @0.2 each. Severance S01: 9 episodes x6 = 54 @0.2222 each.
Total: 192+12+36+60+54 = 354. Splits in manifest: train 318, validation 36.

## Crops

159 distinct per-shot crops. Top: (3840,1920,0,0)x40 full-frame, (1920,800,0,0)x37,
(1920,808,0,0)x21, (3840,1600,0,0)x18, (3840,1604,0,0)x14.
Aspect switching captured per-window: Grand.Budapest 9 distinct crops (1.37:1 / 1.85 / 2.35
segments + pillarbox variants), Dunkirk/Oppenheimer IMAX windows measured on the actual
3 s window rather than inventory crop.

## calib5 pairs (G:/state-aware/calib5/pairNN_{A,B}.mkv)

| pair | title (short) | lo-hi | P(hi) |
|---|---|---|---|
| 01 | Matrix Revolutions | 1.25-1.45 | 0.500 |
| 02 | Dunkirk | 1.25-1.45 | 0.501 |
| 03 | Oppenheimer | 1.10-1.30 | 0.502 |
| 04 | Grand Budapest | 1.30-1.50 | 0.504 |
| 05 | Hereditary | 1.15-1.35 | 0.500 |
| 06 | Drive | 1.10-1.30 | 0.492 |
| 07 | Severance ep | 1.25-1.45 | 0.505 |
| 08 | Black Panther | 1.20-1.40 | 0.497 |
| 09 | Silo ep | 1.25-1.45 | 0.501 |
| 10 | F1 | 1.15-1.35 | 0.505 |
| 11 | Matrix Reloaded | 1.15-1.35 | 0.504 |
| 12 | John Wick | 1.25-1.45 | 0.500 |
| 13 | Quiet Place Day One | 1.20-1.40 | 0.501 |
| 14 | Dune Part Two | 1.20-1.40 | 0.500 |
| 15 | Matrix 1999 | 1.25-1.45 | 0.490 |
| 16 | Ford v Ferrari | 1.20-1.40 | 0.490 |
| 17 | Dune 2021 | 1.10-1.30 | 0.496 |
| 18 | Mad Max Fury Road | 1.20-1.40 | 0.503 |
| 19 | control 1.25v1.25 (Matrix Revolutions) | — | 0.500 |
| 20 | sanity 1.0v1.5 (Black Panther) | — | — |

18 titles covered (16 films + Silo + Severance, one shot each round-robin x2 quota);
pair19 identical control, pair20 wide-gap sanity. Seed 7, 6 s, pair-max light HDR10.
ffprobe clean via render_calib2 verify (PQ/BT.2020/SEI/geometry/timing, 40 files).
Keys: `G:/state-aware/calib5/key.json`. README stays blind.
