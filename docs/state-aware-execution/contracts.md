# Stage contracts (milestone 1, analytic reference)

The reference implementations live in `tools/state_aware/stages.py` (float64 NumPy). Every derived file lives under `G:\state-aware\`.

## Frame input

| Item | Contract |
|---|---|
| Source | 4K HEVC SDR trailers in `G:\trailers`, BT.709 limited range, 8- or 10-bit |
| Working resolution | 1920 wide, aspect preserved, swscale lanczos + `accurate_rnd` + `full_chroma_int` + `bitexact` (`tools/state_aware/extract.py`) |
| Stored form | 16-bit PNG, full-range BT.709 R'G'B' |
| Normalisation | values ÷ **65280**, not 65535. swscale's rgb48 full-range output puts white at 255 ≪ 8 for both 8- and 10-bit sources. |
| Linearisation | zero-black BT.1886, V^2.4: the converter's production `SDRInputMode::DisplayBt1886`. Then BT.709 → BT.2020 and clip to [0, 1]. |
| Agreement with the converter | Compared with `fpl_internal_harness` source previews at 4K (VisionQuest #2 at 30 s, The Odyssey at 30 s): median luminance ratio 1.0001, mean absolute difference 0.05–0.06 nits, p99 0.6–0.9 nits. The residual comes from chroma upsampling (the converter uses its own chroma siting). Before the 65280 fix the ratio was 0.9908. |
| Floor unit | 1/255 (one 8-bit-equivalent code of encoded luminance) for every source. This is a tuning unit, not the literal quantisation step; with 1/1023, 10-bit frames never opened the D gate or the flat masks. |

## Stages

All stages change luminance only and scale each pixel along its own ray, $x' = x \cdot y'/y$. The ray gain is limited per channel: relative input stays ≤ 1 in every channel before F, and nits stay ≤ the target peak (1000) in every channel after F.

| Stage | Domain | Footprint and boundary | Rule |
|---|---|---|---|
| **D** deband | encoded luminance $v = y^{1/2.4}$ | 19×19 max/min window, gaussian σ 3; `reflect` boundary (SciPy default) | $v' = v + g\,(G_3 v - v)$, with $g = 1 - \mathrm{ss}(2c, 4c, \text{range}_{19})$ |
| **E_pre** detail before F | encoded luminance | bilateral grid, 8 px spatial, 0.04 range; floor smoothing σ 0.7 | $v' = b + d\,(1 + 0.6\,\mathrm{ss}(c, 2c, \lvert G_{0.7} d\rvert))$, where $b$ is the bilateral base and $d = v - b$ |
| **F** formation | linear BT.2020 relative → nits | v3 reference: 3×3 boxes, LUT, path-to-white off | `maths/experiments/v3_reference/v3ref.py` `render` |
| **E_post** detail after F | PQ-encoded luminance of the nits output | same bilateral structure | floor in 10-bit PQ codes (1/1023); same gain rule |
| **Es** split detail | as E_pre / E_post | as above | gain √1.6 at each side of F, so the total nominal gain matches 1.6 |

## Formation amplitude

Every order uses $A_0$, computed from the original frame (`v3ref.formation_A`). This fixes the amplitude only. It does **not** keep the frame budget: $\overline{Wy' + A_0 y'^5}$ changes whenever D or E change $y$. The budget is therefore measured, not assumed: `budget_use` is the added mean luminance over $W\,\bar y_0$, divided by $\beta W \bar y_0$ with $\beta = 0.1$, so values above 1 exceed the converter's default 10 % budget. A native-A ablation (A recomputed from each order's actual F input) is a separate run.

## Formation reference vs converter

v3 reference at 4K on the converter's own source preview, VisionQuest #2 at 30 s, path-to-white off:

| | Value |
|---|---|
| Formation amplitude, reference vs fitted from converter output | 239.624 vs 239.620 |
| Mean absolute difference | 0.0069 nits |
| p99 absolute difference | 0.087 nits |
| Maximum absolute difference | 0.46 nits |

The converter's preview output is FP16 (`rgba16-float`). Its quantisation step at 500 nits is 0.25 nits, which accounts for the maximum difference.
