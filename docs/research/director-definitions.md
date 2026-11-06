# Scene director: definitions (draft for agreement)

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

**Action space:** existing native controls only; no new controls will be added:
- look level
- detail multiplier
- deband floor
- the v4 formation stages (shadow taper, path-to-white, sky gate)

The exact parameters of each still need to be inventoried from the native code.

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

Still to check: whether the current look level actually moves highlight headroom/area while keeping mid-tones anchored. This must be measured on the rendered slider levels before "look" is treated as an HDR-strength control.

## 5. Success criteria

**Loupe:** on held-out shots, its failure flags agree with your "worse because X" labels.

**Director**, on held-out shots and blind:
- it ships no hard-limit damage;
- it is never worse overall than any fixed setting;
- it is preferred on the shots where it departs from that setting.

**Ceiling:** your own repeat consistency (retest) bounds how precisely taste can be learned per shot. Below that ceiling, the scene-aware value has to come from correctness, i.e. from Loupe and the $w_k(s)$ weights.
