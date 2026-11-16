# Scene-director strength signal (luminance and chrominance)

How the validated brightness signal works and how to use it in the SD RC, plus a measured exploration
of a chrominance analog. Research notes; the native runtime implementation is deferred (soon, not
yet). Data: the 92 definite-rated brightness renders (`loupe-meters-results.md`) and the joint Loupe
features (`cmake-build-director/loupe-joint/features.json`).

## 1. Luminance strength (validated)

A render is "too dim" when its highlights never rise above diffuse white (203 nit), not when its
average brightness is low. Three measures from the rendered linear luminance `Y` and source `Y_src`:

| measure | formula | too-dim | usable | overshoot |
|---|---|---|---|---|
| headroom | `log2(p99.9(Y)/203)` | -0.37 | +0.42 | +1.17 |
| bright area | `mean(Y > 203)` | ~0 (p90 0.007) | p90 0.125 | ~0 |
| avg light | `mean(Y)/(203*mean(Y_src))` | 1.05 | 1.09 | 1.07 |

(medians; 44/44/3 renders.) Headroom and bright area separate the classes; avg light barely does.
The setting is the prior (it sets the allowance); the measurement says whether the shot used it (at
budget 1.6, usable realised avg-light 1.15, too-dim stalled at 1.05). Validated decision: a small
logistic on `setting + these 3 measures` (AL-A -0.044, CI [-0.064, -0.024]); strength alone is worse
than the setting (L-A +0.236).

**RC use (closed loop):** propose setting -> render -> measure headroom + bright area -> if headroom
<= 0 and bright area ~0, raise budget/amp; if headroom very large, lower it. Surface the three
measures as per-shot debug stats in the UI first (the native runtime already reduces per-frame
luminance for ShotWhite/cut histograms, so these are the same kind of reduction). Implementation
deferred.

## 2. Chrominance strength (measured exploration)

The analogous question: can we detect oversaturation, especially in already-saturated scenes, the way
headroom detects too-dim? Loupe already computes source-relative chroma measures in ICtCp
(`chroma = norm(ICtCp[..., 1:])`, render `ch` vs source `cs`):

- `colourfulness = mean(ch - cs)` — global chroma expansion (the chroma analog of strength).
- `skin_chroma = mean(log((ch+eps)/(cs+eps)))` on skin — log chroma ratio on skin.

Measured across the brightness verdict classes:

| class | colourfulness median | skin_chroma median |
|---|---|---|
| usable (44) | +0.0088 | +0.0068 |
| too dim (44) | +0.0097 | +0.0000 |
| overshoot (3) | +0.0084 | +0.0206 |

**Chroma is a separate axis from brightness.** Global chroma expansion is ~+0.009 for every brightness
class — it does not predict too-dim/usable, and brightness does not predict it. This matches
the archived [director-definitions.md](../archive/research/director-definitions.md) (colour volume is a separate axis).

**But the chroma signal does flag the oversaturation example.** v10 (the one skin complaint):

| render | verdict | colourfulness | skin_chroma |
|---|---|---|---|
| v10/c01 | too dim | +0.0085 | **+0.0870** |
| v10/c02 | usable | +0.0085 | **+0.0870** |
| v10/c03 | usable | +0.0085 | **+0.0868** |

v10's global colourfulness is normal (+0.0085) but its skin_chroma is +0.087 — about 12x the usable
median (+0.007). The skin oversaturation is real and skin-localised, and the chroma measure flags it
independently of the brightness verdict (all three candidates share it). The most chroma-expanded
shots overall (b01, +0.0335) include both usable and too-dim renders — again, chroma expansion is
independent of brightness.

So a chroma-strength signal works as expected for flagging the example: source-relative chroma
expansion, localised to the relevant region (skin), stands out as an outlier.

## 3. What stops a chroma gate today

1. **No labelled oversaturation cases.** Only v10 (one skin complaint) plus one other note. We can see
   v10 is an outlier but cannot fit or validate a threshold from one example — the same label starvation
   as the damage meters. Synthetic injection or a visible-pair rating round is needed.
2. **Content dependence.** Already-saturated scenes (b01) expand chroma naturally; "too much" depends
   on the source and the region (skin vs sky vs neon). The measure is source-relative (ch - cs), which
   handles the baseline, but the acceptable expansion varies by content.
3. **Hue, not just magnitude.** Oversaturation often looks wrong because hue shifts, not only because
   chroma grows. `skin_hue_drift` captures that; a pure chroma-magnitude gate misses hue errors.
4. **Chroma masking.** In saturated scenes added chroma is less noticeable (masking), so a fixed
   threshold over-flags them. A perceptual weighting (castleCSF chromatic channels / ColorVideoVDP)
   is needed for a principled gate, analogous to the luminance visibility gate.

## 4. Direction

- Luminance strength: validated, ready for the SD back-off policy and UI stats (implementation soon).
- Chrominance strength: the source-relative expansion measure already flags the oversaturation
  example; a gate needs labelled oversaturation cases + hue awareness + perceptual masking. Pair it
  with the synthetic-damage track (`loupe-critic-direction.md`) so chroma and luma damage are labelled
  together.
