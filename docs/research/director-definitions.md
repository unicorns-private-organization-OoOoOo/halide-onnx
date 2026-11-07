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

**Action space:** existing native controls only; no new controls will be added. Inventory from `state_aware/stream_main.cpp` (CLI order `WIDTH HEIGHT ORDER GAIN DEBAND_FLOOR E_MULT LOOK AMP_MAX V4_FIXES WHITE`):

| Control | What it does | Default |
|---|---|---|
| `GAIN` | base detail gain (`1+(gain-1)*ramp`) | 1.6 |
| `E_MULT` | scales the detail excess for the JD4 stage, 0–1.5 | 1.0 |
| `DEBAND_FLOOR` | deband threshold in 8-bit codes | 4 |
| `LOOK` | chroma request and path-to-white pull strength; **not** luminance (measured below) | 1.25 |
| `AMP_MAX` | highlight amplitude ceiling in nits; the per-frame light budget usually binds first | 700 |
| `V4_FIXES` | `ptw`, `taper`, `sky` on/off | all on |
| `WHITE` | white estimate per shot (with cut detection) or per frame | shot |

Every control is a single global value. Skin and sky protection exist only as internal masks that modulate `LOOK`; no control targets skin or sky directly. A "protect skin" repair can therefore only lower `LOOK` for the whole shot, or toggle the existing protections.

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

**Measured (2026-11-07, 22 retest shots, every 12th frame):**
- **`LOOK` 1.0→1.6 leaves luminance flat but raises colour.** p99.9 luminance, the share above 203 nit and the median are unchanged to within 1 nit. Formation scales channels as `tone*(1+cc*z)`, which holds luminance while raising saturation (median relative chroma typically +0.06 to +0.2). The brightest single channel (render MaxCLL) moves a little: within −13 to +19 nit, under 3% in all but two shots (+4% and +13%). Each shot's HDR10 metadata uses the maximum over its levels, so all levels share identical metadata. The slider sessions therefore rated **colour**, not HDR strength.
- **`AMP_MAX` controls highlights** in some shots. At `LOOK` 1.25 and AMP_MAX 300→1500, p99.9 rose 158→346 nit, 136→244 and 133→228 in three shots, while mid-tones did not move. In most shots it plateaus by 700, because the per-frame budget (1.1·203·mean luminance) binds. Dark shots barely change at any setting.
- Data: `G:/state-aware/retest1/look_measurements.json` and `amp_max_measurements.json`.

So with existing controls, "stronger HDR" means a higher `AMP_MAX`. The budget (`sa_budget.cpp`: 1.1·203·mean luminance) is hardcoded, not a control, and it caps most shots by about 700. Loosening it would be a native change outside the current action space.

## 5. Success criteria

**Loupe:** on held-out shots, its failure flags agree with your "worse because X" labels.

**Director**, on held-out shots and blind:
- it ships no hard-limit damage;
- it is never worse overall than any fixed setting;
- it is preferred on the shots where it departs from that setting.

**Ceiling:** your own repeat consistency (retest) bounds how precisely taste can be learned per shot. Below that ceiling, the scene-aware value has to come from correctness, i.e. from Loupe and the $w_k(s)$ weights.
