# SD2: label set (native-observer probe loop, train shots)

Native observer re-measure (final generator, exact stencils + full-res CLL):
11 ms/frame at 1920x1012 on the 1650 (200 iters; 2.2 ms at 960x506, 0.76 ms at
480x253 — linear in pixels). The 5x5 exact stencils cost the earlier 0.06 ms
figure ~180x. The ≤1 ms path is quarter-res internals + verifying decision
agreement holds — follow-up shared with SD4, not done here. Values unchanged
(edge/gamut exact per SD1 parity).

## Collection (`tools/state_aware/make_sd_labels.py`)

12 train titles (8 colourful: minecraft, spider-verse, cat_in_hat, hunger_games,
clayface, f1, 12_12_12, agatha; 4 dark: quiet_place, dune, nocturne,
oppenheimer), 3 shot windows each from shots.py cuts (2%/3s windows, serial G:
I/O). Per shot: native probe loop for emult (edge>1.15, ×0.8, ≤5) then look
(out709>0.02, −0.1, ≤5); 120×68×16 sa_features grids (native features_probe) +
native observer summary for 3 frames; perturbation grid (emult×0.8/×1.25,
look±0.05/±0.1 + centre) with edge/out709/apl. Saved to
`G:/state-aware/sd-labels/` (36 json + 108 .f32 grids + manifest.json, 55 MB).

## Results

- 36/36 shots, 0 failures (one 60-min timeout split the run; resumed for 7).
- Wall time ≈ 70 min total (~2 min/shot... plus cuts ~25 min for 12 titles).
- Rule 1 fired on 24/36, rule 2 on 27/36.
- emult: 1.0×12, 0.64×10, 0.512×8, 0.8×4, 0.41×2. look: 1.0×13, 1.05×13, 1.25×9, 1.15×1.
- Spot check vs Python loop: minecraft shot 1 (emult 0.64) and Alien/Barbie
  probe traces from step 5 agree in direction and magnitude; full Python-loop
  cross-check not run (decision agreement on 144 frames was 140/144).

Note: shots.py saves `{title}_shots.json` per run — one part per title used,
no overwrite occurred.
