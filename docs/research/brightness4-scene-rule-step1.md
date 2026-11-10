# Brightness4 step 1: does source brightness predict overshoot?

**Answer: no. Step 2 (a prospective brightness-rule test) was not started.**

## Method

All 36 human-rated shots from brightness1–3 were re-decoded from their original SDR sources: the same 144-frame window, sampled at 4 fps, 480 px wide, limited-range luma normalised to 0–1. Four measures were taken: mean luma, 99th percentile, fraction ≥0.9 (near-white) and fraction ≥0.7. Each was compared with the latest human verdict for every rendered setting. Data: `cmake-build-director/brightness4-scene-rule/retrospective-shots.json`. No ratings, renders or defaults were changed.

## Result

Across the 36 shots, 1.6/1500 received 26 usable, 3 reject, 5 uncertain and 2 skipped verdicts. The three overshoots are b06 (The Batman, mean 0.152), w11 (Lord of War, 0.180) and w01 (Walter Mitty, 0.360).

| Measure | Overshoot values | Usable shots inside the overshoot range |
| --- | --- | ---: |
| Mean luma | 0.152–0.360 | 12 / 26 |
| 99th percentile | 0.68–0.88 | 14 / 26 |
| Near-white fraction | 0.000–0.006 | 20 / 26 |
| ≥0.7 fraction | 0.001–0.047 | 18 / 26 |

The overshoots sit in the middle of the distribution, not at the bright end. The brightest shots (v05 mean 0.867, v10 0.481, v01 0.326, b01 0.294) were all usable at 1.6/1500. Any single threshold that excluded all three overshoots would also move between 12 and 20 usable shots to a dimmer setting. Dark shots (w12, w06, w08, v12) were usable only at the bright setting.

The "dark helps, bright overshoots" reading of brightness3 came from its stratum labels. Brightness3's bright stratum was relative to each film's median, so its "bright" windows had absolute means of 0.18–0.36. Measured on absolute brightness, the pattern does not hold.

## Interpretation

Three overshoot events cannot support a fitted rule. They are consistent either with content-specific causes that simple luma statistics do not capture, or with roughly 10% reviewer disagreement on the bright setting. A brightness-threshold policy is not supported. Because the advance criterion failed, building and rendering a prospective rule test would spend a review session on a hypothesis the existing data already contradicts.

Descriptively, fixed 1.6/1500 was usable in 26 of 29 definite judgments, against 1 of 36 for the current 1.1/700 default. Whether to change the default with that roughly 10% overshoot rate is a product decision for the user, not a result of this check.
