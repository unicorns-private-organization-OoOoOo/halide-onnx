# Contour detector check (M2 follow-up)

Scripts: `tools/state_aware/contour_study.py` (synthetic) and `contour_crops.py` (real crops). The fixed-reference variant is `metrics.coherent_steps(..., reference=q_base)`. It takes the run spread from the F baseline, with a floor σ_min = 0.25 code, and reports S1 = Σ|jump| and S2 = Σjump², per 1000 tested directional positions.

## Synthetic: fixed steps, varying noise (512×256 ramp, 300→340 PQ codes, 3 seeds)

| Banded ramp, white noise σ (codes) | 0 | 0.5 | 1 | 1.5 | 2 | 3 |
|---|---|---|---|---|---|---|
| self-normalised density | 11.1 | 14.7 | 11.8 | 6.1 | 2.9 | 1.2 |
| fixed-reference density | 0.66 | 0.79 | 1.06 | 1.50 | 2.31 | 8.69 |

- The self-normalised count rises roughly fourfold as noise is removed from identical steps. **The M2 contour density is confounded by denoising.**
- Gaussian D (σ 3) applied to a noisy banded ramp raises the self count from 3.0 to 50.6 and lowers the fixed-reference count from 2.3 to 0.0.
- **Limitation:** correlated noise (σ1-blurred) at σ ≥ 1.5 codes is itself counted by the fixed-reference detector (smooth ramp: 15–146). Grain-heavy content inflates the fixed-reference metric equally for every order sharing that grain. Treat it as a paired comparison, not an absolute banding score.

## Real crops: the six train frames where D raised the self count most (256×256 around the flat region, A0 from the full frame)

| Frame | self F | self D>F | S1 F | S1 D>F | S2 F | S2 D>F |
|---|---|---|---|---|---|---|
| Hunger Games s28 f2092 | 0.9 | 5.1 | 2.8 | 0.04 | 12.3 | 0.16 |
| Hunger Games s47 f3440 | 2.0 | 3.1 | 8.5 | 3.3 | 48.3 | 16.8 |
| Hunger Games s47 f3441 | 2.0 | 7.8 | 8.0 | 4.2 | 48.6 | 27.4 |
| Hunger Games s47 f3439 | 4.4 | 11.0 | 18.5 | 6.4 | 96.0 | 29.9 |
| Hunger Games s46 f3404 | 4.7 | 18.5 | 14.4 | 2.7 | 65.1 | 11.6 |
| Hexed s52 f2599 | 63.3 | 165.4 | 284 | 136 | 1736 | 805 |

On every frame where the old metric said D made banding worse, step severity against the fixed reference falls by 50–99 %. **Current D reduces step severity; it does not create banding.** Whether it removes wanted grain is still open; that needs the grain-preserving variant and a visual review.
