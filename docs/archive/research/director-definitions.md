# Scene director: definitions (draft for agreement)

> Archived 2026-11-16. Superseded by [the current SD-net RC goal](../../GOAL.md).
> Original location: `docs/research/director-definitions.md`. The taste/preference-learning objective
> below is historical and is explicitly excluded from RC-v1. Bare research document names refer to
> the original `docs/research/` directory; retained measurements are historical, not current goals.

Goal: a director that is always scene-aware. For every shot it chooses the rendering a careful viewer would prefer, while avoiding visible damage. A fixed setting is only a baseline to measure against, never the product.

## 1. Loupe: the critic

For one shot, Loupe compares a candidate HDR render against the original SDR. For each named failure it reports a **severity**, **where** in the frame it occurs, and its **direction** (for example, skin moved toward magenta, or blacks lifted by about 0.5 nit).

Named failures. The list is a starting point; the rating session's reasons extend it, and any "other" reason that keeps recurring becomes a named failure.

| Failure | What you'd see | Loupe today |
|---|---|---|
| skin | faces turn magenta/orange/grey or over-saturated | measured |
| blacks | blacks turn milky grey, or shadow detail disappears | measured |
| clipping | bright areas flatten into blank white | measured |
| white_tint | neutral whites turn bluish or yellowish | measured |
| sky | sky changes hue or bands into steps | hue measured; banding not |
| colour | colours too loud, or washed out compared with the source | measured |
| over_detail | halos, crunchy texture, a "too sharp" look | weak (edge gain only) |
| grain | grain or noise gets louder | not measured |
| blocks | compression blocks become visible, mostly in dark areas | not measured |
| flicker | brightness breathes from frame to frame | separate temporal metric, not in Loupe |

Your A/B notes so far point mostly at over_detail, grain and dark-area blocks, which are the failures Loupe measures worst.

Loupe does not choose. It measures, and the director uses those measurements. A measurement counts as validated only when it agrees with human "worse because X" judgements on held-out shots. Agreement with synthetic damage alone does not count.

## 2. Director: the scene-aware policy

The director acts on Loupe's diagnostics; it does not just reject candidates. Because each diagnostic has a location and a direction, it maps to a corrective control:

| Diagnostic | Corrective direction |
|---|---|
| skin hue drift | protect skin regions (reduce look or chroma change on skin) |
| black lift | stronger shadow taper / lower black lift |
| clipping | earlier highlight roll-off / lower budget |
| white tint | path-to-white / neutral anchoring |
| over-detail / grain | lower detail multiplier |
| blocks in dark areas | higher deband floor, lower detail multiplier |

**Action space:** the user has authorized a new runtime average-light budget control. Existing controls and their defaults remain; the director is not restricted to colour alone. `state_aware_stream` retains positional `WIDTH HEIGHT ORDER GAIN DEBAND_FLOOR E_MULT LOOK AMP_MAX V4_FIXES WHITE` and accepts the named suffixes `--budget-factor VALUE` and `--display-peak VALUE` after any supplied positional prefix.

| Control | What it does | Default |
|---|---|---|
| `GAIN` | base detail gain (`1+(gain-1)*ramp`) | 1.6 |
| `E_MULT` | scales the detail excess for the JD4 stage, 0–1.5 | 1.0 |
| `DEBAND_FLOOR` | deband threshold in 8-bit codes | 4 |
| `LOOK` | chroma request and path-to-white pull strength; primarily a colour control, not a calibrated brightness axis | 1.25 |
| `AMP_MAX` | nominal tone endpoint at normalized luminance 1; caps the extra fifth-power amplitude at `AMP_MAX - 203`, subject to budget and output limits | 1500 nit (native; was 700) |
| `--budget-factor` | permitted frame-average luminance relative to `203 * mean(original SDR linear luminance)` | 1.6 (native; was 1.1) |
| `--display-peak` | linear output channel ceiling and tone-curve peak, in nits; also the declared HDR10 mastering peak in GPU video output | 1000 |
| `V4_FIXES` | `ptw`, `taper`, `sky` on/off | all on |
| `WHITE` | white estimate per shot (with cut detection) or per frame | shot |

Each CLI control is constant for one invocation, while the budget is recomputed from the original source each frame. A future scene policy can choose these values per shot; this change does not implement that policy or introduce a per-frame control stream. Skin and sky protections are internal masks; there is no separately adjustable skin-only scalar. Any proposed repair must be rendered and rechecked by Loupe, rather than assuming a control affects only the named defect.

The director works in two steps:
1. **Repair:** start from a proposal, ask Loupe what is wrong, and adjust the matching control. Repeat while each step removes damage.
2. **Choose:** among candidates that are repaired or undamaged, choose by the objective below.

This is where the work matters most. Loupe supplies the facts; the director decides what to do about them.

## 3. Objective: taste weighed against correctness, per shot

For a shot $s$ and a candidate rendering $c$:

$$U(s,c) = T(s,c) - \sum_k w_k(s)\,D_k(s,c)$$

where:
- $T$ is **taste**: how much you prefer $c$ to the other candidates for the same shot.
- $D_k$ is Loupe's damage severity for failure $k$.
- $w_k(s)$ weights each failure **for this shot**. For example, skin-hue weight is high when faces dominate and near zero when there is no skin. Black-lift weight is high in dark scenes.

**Taste is differential.** It is learned only from comparisons between candidates of the same shot: A/B picks and slider choices. It is never learned as an absolute target value. Only differences within a shot carry information, which is what the existing shared-utility BT/PL fit already assumes.

**Correctness constraints.** Damage above a hard limit (for example, a clearly visible skin shift) is not traded against taste: such candidates are excluded. Below that limit, damage is a soft cost weighed against taste.

**Learning $w_k(s)$.** These weights are learned from the same human comparisons. When you prefer a stronger render despite a small black lift, that tells us how much that failure matters in that kind of shot.

## 4. "Stronger HDR", defined by measurement

"Stronger" means more of the extra range HDR offers, while diffuse content stays where the SDR placed it. It is measured on the output, not inferred from a parameter name. Diffuse white is 203 nit.

- **Highlight headroom:** p99.9 luminance relative to diffuse white (in stops).
- **Highlight area:** fraction of pixels above diffuse white.
- **Highlight local contrast:** contrast within regions above diffuse white.
- **Mid-tone anchoring:** median and mid-tone luminance shift against the SDR reference. Ideally about 0; this is a correctness term, not strength.
- **Colour volume (separate axis):** chroma expansion beyond the SDR gamut. It is not counted as "strength" unless we decide otherwise.

**Historical measurements (2026-11-07, 22 retest shots, every 12th frame):**
- The `LOOK` sweep primarily changed colour. Sampled luminance summaries were nearly flat at the then-current budget and amplitude settings, but peak channels moved from -13 to +19 nit across 1.0 to 1.6. Each shot used identical HDR10 light metadata across its levels. This is not proof that `LOOK` preserves luminance under every control combination.
- The earlier `AMP_MAX` sweep varied the formation endpoint with a fixed 1.1 budget factor. Some shots responded and others plateaued. The two limits can bind separately; the budget is not universally the limiting one.
- Historical data: `G:/state-aware/retest1/look_measurements.json` and `amp_max_measurements.json`. Those nondefault-amplitude runs used the old JD4 predictor fixed at 700, so they must not be silently reused as results of the newly coherent control path.

**New budget control:** for factor `b`, the budget is `B = (b * 203) * mean(Y_source)`. Formation and path-to-white use that budget; final projection still enforces it and the display-peak channel ceiling. JD4 now uses the same budget factor and `AMP_MAX` for both of its amplitude predictions, retaining the original source as the budget reference.

**Native defaults raised to 1.6 / 1500** at the user's direction after brightness1–3: across 36 rated shots this setting was usable in 26 of 29 definite judgments, against 1 of 36 for 1.1 / 700 (`docs/research/brightness4-scene-rule-step1.md`); it overshoots roughly one shot in ten and no source-brightness rule predicted which. All five native tools default to it. The Python research render tools keep their recorded implicit 1.1 / 700 so existing session keys verify unchanged; they always pass both controls to the native stream.

`b=1.6` permits 60% more frame-average luminance than the SDR-linear reference mapped at 203 nit, not a uniform 60% exposure increase. `AMP_MAX` can still limit the highlights before that allowance is used. Conversely, a tight budget can make a higher `AMP_MAX` ineffective. Neither control changes the 203-nit reference or the output ceiling, and neither guarantees a perceptual improvement or whole-chain brightness monotonicity.

Accepted controls: finite `b >= 1`, with finite float32 `b*203`; finite `AMP_MAX >= 203`, with finite float32 `5*(AMP_MAX-203)`; finite display peak with `203 < peak <= 10000`. These are numerical-domain checks, not blanket safety guarantees for invalid source data or unrelated controls. Delivered linear pixels never exceed the display peak, so `AMP_MAX` above the peak is only a nominal endpoint. For a higher-nit master, raise `--display-peak` and `AMP_MAX` together; with the 700 default, `AMP_MAX` still limits highlights well below a 2000- or 4000-nit peak.

**Display peak:** `--display-peak N` replaces the former fixed 1000-nit ceiling in formation, path-to-white premap, JD4 headroom, detail limiting and projection. The GPU video path writes N as the mastering-display maximum luminance; MaxCLL/MaxFALL remain measured. The default reproduces the previous output byte-for-byte (formation outputs are specialized at 1000 so the compiler keeps its former constant-folded arithmetic). Only 1000 has been viewed on a real display; other peaks are verified numerically. See [display-peak verification](../../research/results-display-peak.md).

Test each axis conditionally, then test combinations: changing budget or amplitude also changes JD4's prediction and the colour-protection path. Separate preferred settings cannot simply be added together without interaction checks. See [budget-control verification](../../research/results-budget-control.md) for commands and exercised cases.

## 5. Success criteria

**Loupe:** on held-out shots, its failure flags agree with your "worse because X" labels.

**Director**, on held-out shots and blind:
- it ships no hard-limit damage;
- it is never worse overall than any fixed setting;
- it is preferred on the shots where it departs from that setting.

**Ceiling:** your own repeat consistency (retest) bounds how precisely taste can be learned per shot. Below that ceiling, the scene-aware value has to come from correctness, i.e. from Loupe and the $w_k(s)$ weights.
