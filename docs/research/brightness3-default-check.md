# Brightness3: default brightness-setting check

## Status

**Prepared; awaiting user review.** Luma was measured on 886 eligible segments (one midpoint frame each, source only). The cohort bound 12 windows, one dark-half and one bright-half per film, with zero technical exclusions. All 36 cells passed Main10/PQ/BT.2020/limited-range, mastering/light SEI, frame-count and timing checks; full-frame deduplication found no aliases, giving **36 unique candidates**. The session is published at `G:/state-aware/brightness3/` (`Start review.cmd`, README). The launcher reports 0/36; all media hashes verify; the decision script refuses to run before all 36 verdicts are terminal. Tooling: `tools/state_aware/brightness3_{prepare,review,analyze}.py` and `brightness3_review.lua`, with code hashes bound in the session's `verification.json`. No defaults were changed.

**Result: INCONCLUSIVE** (frozen rule, run once). Per-shot verdicts, current / intermediate / candidate: 1/4/8 usable, 9/6/2 reject, 2/2/2 skipped. 1.6/1500 failed the ≤1-reject condition (2) and the worst-case condition (4 > 3). Both candidate rejects were bright-stratum shots (w01 Walter Mitty: current and intermediate usable; w11 Lord of War: intermediate usable). In the dark stratum the candidate was usable in all 5 judged shots and the current default in none. The reviewer skipped every candidate of w09 and w10, reporting nothing specular or bright to judge. Before unsealing, they asked that those be treated as brighter-usable; that post-hoc sensitivity gives the candidate 10 usable / 2 reject and still fails. Raw ratings are unchanged.

## Question

Should the runtime defaults change from **budget factor 1.1 / AMP_MAX 700** to **1.6 / 1500**?

This is a settings question, not a critic test. No model is fitted, scored or used to pick shots.

## Why another check

Existing evidence favours the brighter setting, but it was observed on panels that did not set out to test a default:

| Panel | 1.1 / 700 usable / reject | 1.6 / 1500 usable / reject |
| --- | --- | --- |
| brightness1 (12 shots, reused calibration) | 0 / 9 | 8 / 1 |
| brightness2 (12 shots, new films) | 0 / 11 | 10 / 0 |

Uncertain/skipped counts are omitted; aliased cells share one judgment. The 1.6/1500 candidate was identified from these results, so it needs a fresh confirmation. brightness1's b06 accepted only 1.1/1500, so the brighter setting is not universally safe; shots where extra brightness could break (dark interiors, night, low-key faces) must be represented.

## Design

- **Shots:** 12 new windows, two from each brightness2 film (Lord of War, Sicario, Arrival, Walter Mitty, The Revenant, Ratatouille). Every new window starts at least 600 s from every brightness2 window in the same film. The titles are not fresh to the reviewer; this test is about settings, so that is acceptable and disclosed.
- **Selection:** the registered brightness2 cut inventory and the same eligibility rules (≥6.5 s segment, 300/600 s edge guards, 144-frame window inside one cut with 0.25 s margins). Seed **202611101**, hash-ranked as in brightness2. No brightness-, content- or model-based selection; technical replacements only, logged.
- **Stratum (fixed before sampling):** one window per film from segments whose source mean luma is in the lower half of that film's eligible segments, one from the upper half. This guarantees dark material without hand-picking. The registered ingest kept cuts but not per-frame luma, so preparation measures each eligible segment's mean source luma with a small source-only decode before ranking; no rendered output or model is consulted.
- **Cells (3 per shot):**

| Cell | Budget | AMP_MAX | Role |
| --- | ---: | ---: | --- |
| current | 1.1 | 700 | shipping default |
| candidate | 1.6 | 1500 | proposed default |
| intermediate | 1.35 | 1100 | fallback if candidate overshoots |

- Everything else matches brightness2: D>J>V, gain 1.6, deband 4, E_MULT 1, LOOK 1.25, v4 fixes, WHITE=shot, 1920 wide, shared HDR10 metadata per shot, full-frame deduplication.
- **Review:** the brightness2 critic-only viewer, self-paced, usable / reject / uncertain / skipped per unique candidate, optional issues. At most 36 judgments, no preference pairs. Neutral labels and hash-random order; settings hidden.

## Decision rule (frozen)

Counts are per shot. A shot's cell takes the verdict of its unique candidate.

- **ADOPT 1.6/1500** if all hold:
  1. candidate rejected in **≤1** of 12 shots;
  2. candidate usable in **≥8** shots;
  3. candidate usable in at least **4 more** shots than current;
  4. treating every uncertain/skipped candidate verdict as reject, the candidate is rejected in **≤3** shots.
- Else **ADOPT 1.35/1100** if the intermediate meets the same four conditions.
- **KEEP current** if both candidate and intermediate are rejected in ≥3 shots and neither beats current by ≥4 usable shots.
- Otherwise **INCONCLUSIVE**.

Also report rejects within the dark stratum separately. If the adopted setting is rejected in two or more dark-stratum shots, flag it even when the rule passes. Skin/oversaturation issue notes are reported per cell; differences between cells in a shot are attributable to brightness, issues present in all cells need a source comparison before blame is assigned.

ADOPT means a recommendation to the user. Changing the shipped defaults stays a separate, explicit decision.

## Limits

One reviewer, twelve shots from six previously viewed films, a single viewing condition. This checks a default, not per-scene direction; a scene-aware policy could still beat any fixed setting.
