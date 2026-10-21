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

## Output flicker: is D@4's "added flicker" visible? (4 clips, `m4-temporal-abs`)
Output flicker is the motion-compensated frame-to-frame change of the delivered output itself, not of its residual against F. It includes motion misregistration, so it is only meaningful relative to F's own output flicker on the same clip. Flow coverage is not recorded per clip; earlier runs showed ≈ 0.92.

| clip | F | E>F | D@4>E>F | JD4 |
|---|---|---|---|---|
| Stick s47 | 11.12 | 12.75 (+15 %) | 12.74 (+15 %) | 12.61 (+13 %) |
| Batman s2 | 11.74 | 13.50 (+15 %) | 13.00 (+11 %) | 12.99 (+11 %) |
| Top Gun s18 | 6.66 | 7.29 (+10 %) | 5.86 (−12 %) | 5.84 (−12 %) |
| Toy Story s14 | 0.93 | 0.93 | 0.93 | 0.93 |

- **D@4 never makes the output less stable than E>F.** It is equal on Stick and steadier on Batman and Top Gun; on Top Gun it is steadier than F itself.
- **The residual-flicker increase from D@4 is a metric artifact:** removing temporally random source grain makes "output − F" vary from frame to frame.
- **The real source of added output flicker is E,** which amplifies grain: +10–15 % over F. JD4 trims this slightly.

**Decision:** no temporal deband smoothing is needed. If temporal work is pursued, the target is E's grain amplification, e.g. a temporal or grain-aware term in the E controller loss. Residual flicker against F should no longer be read as visible flicker when D removes grain.
