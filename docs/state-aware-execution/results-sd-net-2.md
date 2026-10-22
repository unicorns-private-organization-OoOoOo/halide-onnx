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

## Fix round (review response)

Observer: hybrid resolution (edge path at half-res, everything else quarter;
full-res CLL chain dropped as sampled mx_ suffices — it was 3.7 of 5.4 ms).
Final: 7.0 ms/frame at 1920 (1.66 ms with CLL stubbed; scaling linear in
pixels). The ≤1 ms path (kernel fusion / 1-8-res evaluation) is SD4 work.
Decision agreement (hybrid): Alien 29+72 s 0/96 flips edge+o709 (was 7/96 at
quarter); colourful 144: edge 4/144 (≤4 criterion met), o709 0/144. The 7
quarter flips were all borderline (py 1.08-1.14 vs native 1.15-1.18).

Rule 1 re-targeted: edge_gain was already dark-masked, but fired on bright
clips via sliver dark areas (Barbie 27: edge 1.2-1.36 at fractions 0.0007-0.05
vs Alien 0.46-0.92). New gate: edge>1.15 AND median edge_frac≥0.05 (native
idx 1; Python observe reports edge_frac too). Median-based by choice: a mixed
window (half frames firing, half silent) mutes the whole shot — the label says
"no dark-edge problem" only when most sampled frames agree. 1917 (bright):
7/10 muted to emult 1.0, confirming the gate bites where intended.

Probe order policy (documented joint policy, stored in labels): emult loop
first, then look loop from the CHOSEN emult; both traces stored per shot.
Collector rev 2 also decodes once per shot (was ~15 decodes) and resumes from
the manifest.

## Relabel: 220 shots (22 train titles × 10)

- 220/220, 0 failures, ~6 h wall over 5 resumed runs (serial G: I/O).
- Rule 1 fired 148/220, rule 2 fired 151/220.
- emult: 1.0×72, 0.64×49, 0.512×47, 0.8×39, 0.41×13.
- look: 1.0×69, 1.05×63, 1.25×69, 1.15×19 (per-title table below).
- 660 feature grids + manifest, 332 MB under G:/state-aware/sd-labels/.
- Per-title looks: dark titles keep 1.25 (1917 8/10, dune 7/10, f1 9/10,
  quiet_place 6/10, ahsoka 6/10); colourful/muted titles step down (nocturne
  1.0×9, spider-verse 1.0×7, hunger_games 1.0×6, cat_in_hat 1.0×6).
  cross-check not run (decision agreement on 144 frames was 140/144).

Note: shots.py saves `{title}_shots.json` per run — one part per title used,
no overwrite occurred.
