# Loupe critic: findings and direction

> Historical research findings. The active goal and non-preference-fitting RC plan are in
> [../GOAL.md](../GOAL.md); the directions below are retained as context, not a competing roadmap.

Synthesis of the meters results (`loupe-meters-results.md`), a literature survey on synthetic
damage data and castleCSF, and what the validated strength signal means for the scene-director RC.
Research notes; no shipped behaviour change.

## 1. The strength signal, understood from the data

Three measures computed from the rendered output (relative to the SDR source mapped at 203 nit):

| measure | what it is | usable median | too-dim median | overshoot median |
|---|---|---|---|---|
| `p999_stops` | p99.9 luminance in stops over 203 nit (highlight headroom) | **+0.42** | **-0.37** | +1.17 |
| `over203_fraction` | fraction of pixels above 203 nit (bright area) | 0.002 (p90 0.125) | 0.000 (p90 0.007) | 0.002 |
| `mean_ratio` | frame-average / (203 x mean source luminance) | 1.087 | 1.051 | 1.073 |

(44 usable, 44 too dim, 3 overshoot; medians over renders.)

**The criterion is highlight expansion, not average brightness.** Too-dim renders keep their
highlights at or below diffuse white (negative headroom, almost no pixels above 203 nit); usable
renders push highlights above 203 nit. The average-light ratio barely separates the two (1.05 vs
1.09). This matches the historical "stronger HDR" definition in [director-definitions.md](../archive/research/director-definitions.md): more of the extra
range above diffuse white, not a uniform exposure lift.

The setting still matters: at budget factor 1.6, usable renders realised a mean ratio of 1.15 while
too-dim ones only reached 1.05 — the too-dim shots did not use the allowed budget. So the setting
sets the allowance and the measured output says whether the shot actually delivered it.

**Use for the SD RC (closed loop):** render a candidate, measure `p999_stops` and
`over203_fraction`, and steer the setting so highlights land above diffuse white without overshoot.
Near-zero/negative headroom and ~0 bright area => too dim => raise budget/amp; very large headroom
=> overshoot => lower it. The validated model is setting + these measures (AL beats A, log-loss
-0.044, CI [-0.064, -0.024]); strength alone is worse than the setting (L-A +0.236), so keep the
setting as the prior. The measures are cheap (frame statistics, no learned model). Caveat: 11
titles, modest gain, too-dim only; validate on new titles before production.

## 2. Synthetic damage injection is viable and standard

The field builds quality models this way; the idea is not speculative.

- **KADID-10k / KADIS-700k** (https://database.mmsp-kn.de/kadid-10k-database.html): 81 pristine x 25
  distortions x 5 levels = 10k images, 30 crowdsourced ratings each; plus 140k pristine x 5 random
  distortions = 700k *unlabeled* images with open distortion code, used for weak/semi-supervised
  feature learning (DeepFL-IQA). Pattern: generate massive cheap synthetic distortions, rate a small
  subset, pre-train on the unlabeled bulk, calibrate on the rated subset.
- **LPIPS / BAPPS** (https://arxiv.org/abs/1801.03924): the standard perceptual metric, trained on
  synthetic distortions + human similarity judgments.
- **Netflix VMAF** (https://netflixtechblog.com/vmaf-the-journey-continues-44b51ee9ed12): trained on
  subjective scores over encoded (synthetically degraded) content.

**Caveat — the synthetic-to-authentic gap.** DGQA, CVPR 2024 (https://arxiv.org/abs/2405.04167):
adding more synthetic distortion types can fail to help or even hurt real-world generalization.
Implications for us:
- Inject distortions that match what the converter actually does (grain removal, dark-area blocks,
  halos, skin hue shift, black lift), not a generic distortion zoo.
- Keep a small set of real human-labelled examples as the calibration anchor; synthetic alone cannot
  validate a gate (the meters protocol already requires this).
- Gate visibility with ColorVideoVDP so only visibly-damaged pairs are rated (most v5 pairs were
  near-invisible — wasted labels).

## 3. castleCSF as a measurement tool

- **castleCSF** (https://github.com/gfxdisp/castleCSF, https://jov.arvojournals.org/article.aspx?articleid=2793530)
  is a contrast sensitivity function: detection threshold vs spatial/temporal frequency, luminance,
  area, eccentricity, colour direction, background. Fit to 18 psychophysical studies. It is a model
  of near-threshold vision on simple stimuli, **not** a natural-image damage metric by itself.
- **ColorVideoVDP** (https://arxiv.org/abs/2401.11485) embeds castleCSF and adds contrast masking,
  spatial decomposition, colour and temporal processing for real images/video. We already use the
  right tool; castleCSF is its perceptual engine.
- **Psychophysical audit of 34 metrics** (Cambridge + Netflix, https://arxiv.org/abs/2503.16264):
  CVVDP aligns best with human contrast detection (0.89, top of 34) and is one of only two metrics
  that model flicker (relevant to pumping/banding). LPIPS/DISTS are good at contrast masking. No
  metric models supra-threshold contrast constancy; CVVDP-ML variants behave erratically — prefer
  plain CVVDP.
- **Use for us:** castleCSF/CVVDP gives a principled perceptual threshold, which fixes the vacuous
  `region_p99 > 0` gate in the meters results. Gate damage on a real visibility bound (JOD /
  region_max), and use the psychophysical test framework to validate that meters track human
  visibility rather than pixel differences.

## 4. Direction

1. RC runtime integration into backend/UI is the current goal.
2. Next research investment: synthetic damage injection (unblocks the damage meters, which are
   label-starved). A separate frozen protocol: converter-realistic distortions at graded levels,
   CVVDP visibility gate, small real calibration set, pre-train on the synthetic bulk.
3. The strength signal is already validated and ready to slot into the SD back-off policy; no further
   research needed to earn it. Strength handles "bright enough"; synthetic-trained meters handle
   "not damaged".
