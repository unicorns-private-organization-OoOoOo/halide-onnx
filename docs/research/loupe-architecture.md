# Loupe guard architecture: how the pieces fit

> Historical research synthesis. The active SD-net RC objective and TODOs are in [../GOAL.md](../GOAL.md).
> This document is evidence/context, not a prerequisite to perfect Loupe before backend/UI integration.

Synthesis of this session's work. The scene-director models lacked a trustworthy target and the ratings
were too few to fit a preference model (`loupe-joint-results.md`: linear ceiling, arm decides usability,
pairs at chance). The decision: build the **damage/visibility-measuring half first** — a guard, not a
preference predictor. Visibility ≠ undesirability.

## The measures (each validated separately)

| measure | what it answers | status | doc |
|---|---|---|---|
| **Strength signal** | "bright enough?" — highlights above diffuse white without overshoot | validated (AL−A −0.044) | `loupe-critic-direction.md` §1 |
| **Chroma critic** | "how much chromatic change, saturation vs hue, global vs skin?" | P1/P2/P4/P5/P6 pass; ranking signal | `chroma-synthetic-results.md` |
| **Damage meters** | "halo / banding / skin hue / clipping / crush?" | synthetic validation in progress | `loupe-synthetic-damage-results.md` |

## The tools

- `src/chroma_critic.cpp` + `chroma_critic_probe.cpp` — the critic library + probe (`--skin`, `--json`,
  `--raw` absolute-linear modes). Lean-proven colour science (castleCSF + ICtCp + masking).
- `src/chroma_synth.cpp` — controlled ICtCp stimuli that test the critic's proved predictions.
- `tools/state_aware/loupe_damage.py` — converter-realistic graded damage injection + CVVDP gate +
  meter detection/specificity/anchor analysis.
- `tools/state_aware/loupe_guard.py` — per-shot source→render chromatic guard signal (global+skin).

## How they compose

1. **Strength** sets the "bright enough" back-off target on top of the setting prior (closed loop).
2. **Chroma critic + damage meters** score a candidate render: chromatic visibility (global/skin) and
   defect flags. The guard tool produces this per shot.
3. **Regression gate** (`regression-gate-protocol.md`): a v4.x formation change ships only if it wins a
   blind A/B AND does not regress the problem-clip set on these measures.

## Boundaries (honest)

- The critic config is nominal/uncalibrated: absolute peaks are model units, not JNDs. Qualitative
  signals (exceedance, status, radial-vs-hue, global-vs-skin) are the meaningful part.
- Coarse-λ masking is inert as implemented (`chroma-synthetic-results.md`); the masking asymptote isn't
  validated under ICtCp synthesis. Follow-ups, not blockers for the ranking use.
- Synthetic detection ≠ observer certification. No shipped gate without independent-scene calibration
  + a blind A/B (needs the user). Preference stays separate.

## Session deliverables index

See `session-2026-11-15.md`. All on `scene-director`; research only, no shipped change.