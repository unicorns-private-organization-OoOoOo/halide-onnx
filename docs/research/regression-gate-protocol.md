# Regression gate for v4.x formation changes (protocol draft)

Status: **DRAFT for approval** — design only, no renders/changes yet. Roadmap §1b.1 ("Do this first"):
every v4.x formation change must pass a fixed regression gate before it can replace the default look.
Builds on the validated strength signal (`loupe-critic-direction.md` §1), the damage meters
(`loupe-synthetic-damage-protocol.md`), and the chroma-critic guard (`loupe-guard.md`).

## 1. Principle

A formation change is accepted only if it (a) wins a blind A/B against the current default and (b) does
not regress the fixed problem-clip set on the observer metrics or damage flags. The gate is a safety
envelope, not a preference model; the current v4 look stays the default until a change passes.

## 2. Fixed problem-clip set (frozen)

A small, declared set of clips spanning the known failure modes, each with a reason tag:
- shadows / dark edges (shadow crush, dark-block sharpening),
- whites / highlights (clipping, overshoot),
- skies / pastels (hue drift, pale-sky expansion),
- skin (hue/chroma excess; YuNet-gated),
- saturated sets (gamut steering, chroma excess).
Source: the rated shots where these modes appear (reuse `loupe_meters.rated()`), plus any named problem
clips from the v4 review. The set is frozen here; adding clips requires a dated amendment.

## 3. Metrics (per clip, current vs candidate)

- **Strength** (validated): `p999_stops`, `over203_fraction`, `mean_ratio` — highlights must land above
  diffuse white without overshoot.
- **Damage meters**: halo, banding (CAMBI), skin_hue_drift, skin_chroma_excess, new_clipping,
  shadow_crush — thresholds/definitions frozen in the meters protocol. Hard flags default to the
  synthetic-validated set **shadow_crush, skin_hue_drift, skin_chroma_excess**; halo/banding (confounded
  with shadow damage) and new_clipping (insensitive) are reported-only until repaired.
- **Chroma guard**: global/skin visibility peak, radial growth, hue change (nominal critic; ranking
  signal, not a verdict). Regression flag: candidate peak > default × (1 + 0.10) — a *relative*
  tolerance, since the critic is uncalibrated (model units, not JNDs).
- All measured against the same source window/crop/peak; serial G:, BelowNormal, C: outputs.

## 4. Decision rule (frozen)

1. **No regression:** on the problem-clip set, the candidate must not increase any hard damage flag rate
   nor push strength outside the usable band (too-dim/overshoot) relative to the current default, beyond
   a declared tolerance.
2. **Blind A/B:** randomized, labelled current-vs-candidate pairs on the problem clips (and a broader
   sample); the user picks. The candidate must win clearly (declared margin) to ship.
3. Both must hold. A tie or regression keeps the current default. Results reported per clip + aggregate;
   no shipped change without a passing gate + explicit approval.

## 5. Out of scope

Preference modelling (the joint results showed linear ceiling); observer certification of the critic;
temporal pumping (separate protocol). The gate reuses validated measures; it does not create new ones.

## 6. Dependencies / sequencing

Run after the synthetic-damage validation (so the hard-flag meters are known) and the guard tool run.
The blind A/B needs the user; the metric regression check can run autonomously first.