# Loupe guard: per-shot chromatic-visibility signal (design)

Status: tool built (`tools/state_aware/loupe_guard.py`), probe extended and verified; **run pending**
(after the synthetic-damage measure, to keep G: reads serial). Research only; no shipped change.

## Purpose

Turn the validated chroma critic into the scene-director's per-shot chromatic guard signal
(`loupe-critic-direction.md`, chroma-critic purpose): for each shot, measure how much chromatic change
the converter introduces (source → render), globally and on skin, as a ranking/guard evidence vector —
not a verdict. Visibility ≠ undesirability.

## Method

- Shots: the 30 rated shots (`loupe_meters.rated()`); clean `D>J>V` render as the candidate.
- Color management to absolute display-linear BT.2020 RGB (the critic's input domain):
  - source (bt709 γ2.4 [0,1]) → `(src**2.4) @ M709_TO_2020.T * 203.0` (203-nit source white);
  - render (PQ) → `pq_dec` → absolute nits.
- Representative frame: middle of the 12-frame sample (`REP = len(IDX)//2`, source frame 72 ↔ clean
  position 6). All inputs 1920×H; YuNet skin mask (480-wide) upsampled to (H,1920).
- Probe: `halide_onnx_chroma_critic_probe.exe source.raw render.raw --raw 1920 H --skin mask.raw --json`
  (raw float32 absolute-linear mode; no sRGB/EOTF re-scaling). The probe's `--raw` path was verified on a
  known pair (identity peak 0; chroma-shift peak 207.5).
- Output: per-shot JSON — global+skin visibility (peak/exceedance/status), radial (signed/positive/log),
  hue (chord/angle/absolute), coverage, skin fraction. `analyze` aggregates distributions.

## Caveats

- Nominal/uncalibrated critic config: absolute peaks are model units, not JNDs; the qualitative signals
  (exceedance, status, radial-vs-hue split, global-vs-skin) are the meaningful part.
- Single representative frame per shot (not temporal); a temporal guard is a separate protocol.
- The coarse-λ masking limitation (`chroma-synthetic-results.md`) applies; the critic is a ranking signal.

## Run plan

`score` (serial G:, BelowNormal) → `analyze` → results doc. Held until the damage measure completes so
only one G:-reading job runs at a time.