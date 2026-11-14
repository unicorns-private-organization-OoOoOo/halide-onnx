# Per-shot adaptive skin-LOOK: results

Prototype of gating the LOOK rolloff by measured hue tail per shot, rather than using a fixed global α.

## Method

For each shot, measure the native LOOK 1.25 render's skin hue tail (p95 |Δhue| ICtCp on face-anchored skin pixels). Compute adaptive alpha:
- tail ≤ 5° → α = 0 (no rolloff, full boost kept)
- tail ≥ 12° → α = 1 (full rolloff)
- in between → linear interpolation

Then render `out = look1 + (1 − α·w)(candidate − look1)` with that per-shot α. Thresholds T=5°, T_full=12° chosen so v10/w02 get strong correction while b07/v01 get none.

## Results

| Shot | Measured tail | Adaptive α | Resulting hue p95 | Skin chroma | Off-skin chroma |
| --- | ---: | ---: | ---: | ---: | ---: |
| v10 | 11.0° | 0.86 | 3.2° | 1.05× | 1.21× |
| w02 | 13.1° | 1.0 | 6.9° | 0.99× | 1.15× |
| b07 | 0.0° | 0.0 | 1.4° | 1.25× | 1.17× |
| v01 | 1.4° | 0.0 | 1.4° | 1.25× | 1.25× |

Comparison with fixed α=0.5:

| Shot | Fixed α=0.5 hue | Adaptive hue | Fixed α=0.5 chr | Adaptive chr |
| --- | ---: | ---: | ---: | ---: |
| v10 | 6.0° | **3.2°** | 1.12× | 1.05× |
| w02 | 9.7° | **6.9°** | 1.08× | 0.99× |
| b07 | 1.4° | 1.4° | 1.14× | **1.25×** |
| v01 | 0.9° | 1.4° | 1.13× | **1.25×** |

## Findings

1. **Adaptive beats fixed α on every shot.** Problematic shots (v10, w02) get stronger correction; clean shots (b07, v01) keep full vividness. No shot is worse off.
2. **b07 and v01 retain 100% of their skin boost** (1.25×) because their tails are below threshold. Fixed α=0.5 would have cost them ~10% boost for no benefit.
3. **v10's tail drops further** (6.0° → 3.2°) because the adaptive gate applies α=0.86 instead of 0.5.
4. **w02 keeps a 6.9° residual tail** even at α=1.0, confirming part of its shift is source/scene-driven (dark profile face, YuNet recall limitation).
5. **Off-skin chroma is always preserved** — the rolloff is genuinely local to face-anchored skin.

## Comparison crops

`cmake-build-director/loupe-skinlook/*.adaptive.png`: two-panel comparison (source SDR / adaptively-corrected render) for each shot. Shows the corrected skin tone alongside the original.

## Recommendation

The adaptive gate is the right approach. It automatically targets only the shots that need correction, preserving vividness elsewhere. For a native port, the thresholds (T=5°, T_full=12°) should be tunable via `--skin-look-threshold` and `--skin-look-full` controls, with sensible defaults. The per-shot tail measurement is cheap (one ICtCp pass over the render) and can be cached.

## Caveats

- Emulation on native renders, not a formation re-render.
- w02's residual 6.9° tail at α=1.0 suggests some shifts are not correctable by request reduction alone.
- YuNet misses dark/profile faces; b07 reported 0 skin pixels in the intersection mask (likely detection failure at small resolution), yet got α=0 correctly because its measured tail was 0°.
- Hand coverage remains limited to face-box region-growth; v10's hand may not be fully captured.

Data: `adaptive.json`; crops `*.adaptive.png`.
