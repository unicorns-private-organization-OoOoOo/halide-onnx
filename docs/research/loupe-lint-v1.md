# Loupe lint v1: first run (calibration failed)

`tools/state_aware/loupe_lint.py` applies seven source-relative rules (contour, halo, new clipping, shadow crush, skin hue drift, skin chroma excess, brightness pumping). It reuses the frame metrics from `metrics.py`, takes the reference to be the source mapped at 203 nits, and decodes 480 px wide. It ran on the 36 rated shots at 1.6/1500 and on 24 windows from the two long-form excerpts. Data: `cmake-build-director/loupe-lint/results.json`. Visibility gating with ColorVideoVDP is not wired in yet.

## Result: not usable as a lint gate yet

- **Structure rules fire everywhere.** Halo fired on 34/36 rated shots (median p99 overshoot 38 PQ codes) and contour on 18/36. On the plain 203-nit source reference, the contour detector itself finds a median density of 145. `metrics.py` was designed to compare output against the converter's *formation-only* baseline. Against the raw source, intended tone expansion reads as halo and contour. These rules need that baseline: the same shot rendered with detail stages off.
- **The long-form windows are misaligned.** Median halo is 381 codes and flicker p95 is 38, against 4.5 on the rated clips. Seeking separately into the render and into the source does not land on the same frames, so the long-form numbers are invalid and are not interpreted here.
- **The source-relative colour rules behave sensibly.** Skin hue drift fired only on b12 (+11.5°) and w02 (+8.5°), matching the earlier screen; v10 measured +3.1° and did not fire. New clipping fired on 2 shots and shadow crush on none of the rated shots.
- **Brightness pumping fired on 17/36 rated shots.** The 6-second rated windows contain cuts, where the converter's per-shot white legitimately changes the render-to-source ratio. The rule needs cut detection before it means anything.

Fire counts are not error rates: shots without user issue notes are unlabelled, not clean.

## Next fixes

1. Render a formation-only baseline per shot (the stream with detail stages off) and run the halo and contour rules against it, as `metrics.py` intends.
2. Align long-form windows by frame index from a single decode instead of separate seeks.
3. Measure pumping within cuts only, using the existing cut detector.
4. Add the CAMBI banding detector from libvmaf, and gate each fire on ColorVideoVDP visibility.
5. Set thresholds from distributions on accepted shots plus inspection of flagged crops, not from the absence of notes.

Research basis (agent survey, links not individually re-verified): checklist rewards ([Viswanathan et al. 2025](https://arxiv.org/abs/2507.18624)), rule-based rewards ([OpenAI 2024](https://openai.com/index/improving-model-safety-behavior-with-rule-based-rewards)), IQA-as-loss hacking ([arXiv 2405.20392](https://arxiv.org/html/2405.20392)), overoptimization ([Gao et al.](https://arxiv.org/abs/2210.10760)), tone-mapping metric adaptation ([Chen et al. 2026](https://www.cl.cam.ac.uk/~rkm38/pdfs/chen2026_tmo_metric.pdf)), CAMBI ([Netflix](https://github.com/Netflix/vmaf/blob/master/resource/doc/cambi.md)).
