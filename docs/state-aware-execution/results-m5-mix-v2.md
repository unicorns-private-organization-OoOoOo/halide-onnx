# Learned mixer on the report set (final EMA weights, fixed epoch)

Δ against JD4 at matched detail (|Δd| ≤ 0.002). CIs resample titles. Frames with an empty halo zone are excluded.

| target | frames (matched/all) | titles | median Δp99 | mean Δp99 [95 % CI] | improved | mean Δdrift (nits) [CI] | Δdrift > 0 | mean Δcontour | mean Δo |
|---|---|---|---|---|---|---|---|---|---|
| 1.2 | 57/57 | 5 | -1.5 % | -1.7 % [-2.2, -1.2] | 54/57 | -0.0023 [-0.0028, -0.0017] | 2/57 | -0.65 | -0.00037 |
| 1.3 | 54/54 | 5 | -1.4 % | -1.6 % [-2.0, -1.3] | 52/54 | -0.0042 [-0.0053, -0.0031] | 1/54 | -1.16 | -0.00307 |
| 1.4 | 51/51 | 5 | -1.2 % | -1.2 % [-1.4, -1.1] | 51/51 | -0.0059 [-0.0072, -0.0045] | 0/51 | -1.27 | -0.00176 |

Mean |w − 1| on edges: 0.050.

## Reading
- **Setup:** fresh report set (60 validation stills, none used for monitoring), a schedule fixed in advance, EMA weights, all three targets, and a drift hinge of 20 (previously 5).
- **The improvement is clean but small:**
  - Halo p99 −1.2 to −1.7 %, with title-clustered CIs excluding zero; 51–54 of 51–57 frames improved.
  - Drift, contour and orthogonal energy all improve as well. Drift gets worse on only 0–2 frames.
- **The earlier −8.6 % (`mix_s`) did not hold:**
  - It came from a weaker drift penalty, which bought halo with drift.
  - It was also measured on a small set that had been watched during training.
  - With drift held non-inferior, the model is conservative (edge |w − 1| 0.05, against 0.10–0.21 before). It performs on par with the analytic edge rule (−1.4 %).
- **Conclusion:** under strict drift non-inferiority, the two-basis E is worth about 1.5 % halo, learned or analytic.
- **Not established:** whether more halo can be bought for a fixed amount of drift. `mix_s` differs from v2 in three ways at once: the drift hinge (5 vs 20), the evaluation set (13 monitored frames vs 60 fresh) and the targets. Its aggregate −8 % halo / +0.004 nits is therefore not an exchange rate. Measuring one needs a sweep over the drift hinge weight on this same report set, with paired title-clustered CIs.
