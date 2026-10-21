# Consecutive-frame check (validation, 48-frame clips)

`tools/state_aware/temporal_check.py`. Chains: E>F, D@4>E>F and JD4, scored against native F alone.

## Full run (14 clips; started before the metric fixes)

| chain | flicker mean (PQ codes) |
|---|---|
| E>F | 0.98 |
| D@4>E>F | 1.42 |
| JD4 | 1.34 |

- **Only the flicker column is reliable.** D@4 deband raises residual flicker by about 45 %, and JD4's E logic recovers part of it.
- **The run's pumping columns are invalid.** Toy Story s14 contains near-black frames, where log(mean_out / mean_F) blows up (2.66).
- **The run's over-budget counts are invalid.** They used a 1e-6 tolerance; GPU float32 reductions land within 6e-6 of the limit.

## Re-score with the fixed metric (Toy Story s14, Batman s2)
The fixed metric skips F means below 0.5 nit, reports the absolute step in nits, and uses a budget tolerance of 1e-4.

| chain | pump step mean | pump step max | exposure range (log) | flicker | over-budget frames |
|---|---|---|---|---|---|
| E>F | 9.7e-4 | 0.0196 | 0.026 | 1.03 | 0 |
| D@4>E>F | 9.7e-4 | 0.0196 | 0.026 | 1.30 | 0 |
| JD4 | 8.7e-4 | 0.0196 | 0.025 | 1.30 | 0 |

- **The Toy Story artifact is gone:** pump step max 2.66 → 0.0018.
- **Pumping is identical across chains and small.** The largest step is 2 %, and it is in Batman s2 for every chain, so it comes from formation itself, not from D or E.
- No frames are over budget.

## Conclusion
Pumping is not a D/E problem. The one real temporal cost is the flicker added by D@4, which makes the temporal deband controller (astra option 3) a concrete target. Candidates: temporally smoothing the deband gate, or a learned D strength that penalises the temporal residual.
