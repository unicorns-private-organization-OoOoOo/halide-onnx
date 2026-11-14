"""Quality metrics for the state-aware study.

All metrics compare an output O against the analytic baseline B (formation alone) on the
same source frame. Units follow goal.md: q = 1023 * PQ(Y_nits) for contour, noise, halo and
detail; nits for drift, highlights and safety; CIE 1976 u'v' for chroma and hue. Every mask
is computed from the SOURCE frame only, so no stage can change which pixels are judged.

Reviewed with astra (aishenji/gpt-6-astra): detail reports an orthogonal-energy term so that
tone changes and noise are not read as detail; contour has a coherent-step measure besides the
raw step percentile; noise uses a mask eroded by the filter support; halo is overshoot beyond
the baseline's local envelope (the plain edge deviation is kept as a diagnostic); safety is
checked per channel; the brightness budget is checked against the source frame; temporal
correspondences must be in bounds and consistent, with coverage reported.
"""
import numpy as np
import cv2
from scipy import ndimage as nd

from stages import WGT, pq_encode

M2020_TO_XYZ = np.array([[0.636958048, 0.144616904, 0.168880975],
                         [0.262700212, 0.677998072, 0.059301716],
                         [0.0, 0.028072693, 1.060985058]])
D65_UV = np.array([0.19783000664282654, 0.46831999493876675])
DETAIL_SCALES = (1.0, 2.0, 4.0)
REFERENCE_WHITE = 203.0
BRIGHTNESS_BUDGET = 0.1


def pq_codes(nits_rgb):
    return 1023.0 * pq_encode(nits_rgb @ WGT)


def source_masks(x_source, code):
    v = np.maximum(x_source @ WGT, 0.0) ** (1.0 / 2.4)
    local_range = nd.maximum_filter(v, 9) - nd.minimum_filter(v, 9)
    gradient = np.hypot(nd.sobel(v, 1), nd.sobel(v, 0)) / 8.0
    edge = gradient > 12.0 * code
    texture_energy = nd.gaussian_filter(np.abs(v - nd.gaussian_filter(v, 1.5)), 2.0)
    visible = v > 4.0 * code
    flat = (local_range < 3.0 * code) & visible
    return {
        "flat": flat,
        "flat_core": nd.binary_erosion(flat, iterations=4),
        "texture": (texture_energy > 1.5 * code) & (texture_energy < 12.0 * code) & ~nd.binary_dilation(edge, iterations=2),
        "edge": edge,
        "ring": nd.binary_dilation(edge, iterations=3) & ~nd.binary_dilation(edge, iterations=1),
        "halo_zone": nd.binary_dilation(edge, iterations=16) & ~edge,
        "highlight": v > 0.85,
        "shadow": visible & (v < 0.25),
        "midtone": (v >= 0.25) & (v <= 0.85),
    }


def halo_masks(x_source, code):
    v = np.maximum(x_source @ WGT, 0.0) ** (1.0 / 2.4)
    gradient = np.hypot(nd.sobel(v, 1), nd.sobel(v, 0)) / 8.0
    edge = gradient > 12.0 * code
    return {"ring": nd.binary_dilation(edge, iterations=3) & ~nd.binary_dilation(edge, iterations=1),
            "halo_zone": nd.binary_dilation(edge, iterations=16) & ~edge}


def _band(q, sigma):
    return nd.gaussian_filter(q, sigma * 0.5) - nd.gaussian_filter(q, sigma)


def detail_gain(q_out, q_base, mask, min_samples=256):
    result = {"detail_samples": int(mask.sum())}
    for sigma in DETAIL_SCALES:
        key = f"s{sigma:g}"
        bo, bb = _band(q_out, sigma)[mask], _band(q_base, sigma)[mask]
        energy = float(np.dot(bb, bb))
        if bb.size < min_samples or energy <= 1e-9 * bb.size:
            result.update({f"detail_gain_{key}": float("nan"), f"detail_energy_{key}": float("nan"),
                           f"detail_orthogonal_{key}": float("nan")})
            continue
        gain = float(np.dot(bo, bb) / energy)
        residual = bo - gain * bb
        result[f"detail_gain_{key}"] = gain
        result[f"detail_energy_{key}"] = float(np.sqrt(np.dot(bo, bo) / energy))
        result[f"detail_orthogonal_{key}"] = float(np.dot(residual, residual) / energy)
    return result


def flat_steps(q, mask):
    steps = np.concatenate([np.abs(np.diff(q, axis=1))[mask[:, 1:] & mask[:, :-1]],
                            np.abs(np.diff(q, axis=0))[mask[1:, :] & mask[:-1, :]]])
    return float(np.percentile(steps, 99)) if steps.size else float("nan")


def coherent_steps(q, mask, minimum_jump=1.0, t_threshold=5.0, side=6, reference=None, sigma_min=0.25):
    """Localised jumps between two flat runs: |mean(right) - mean(left)| against the variation
    inside each run. With reference, that variation is taken from the reference image (the F
    baseline) instead of q, so an order cannot raise its count by removing its own noise.
    Returns density and severities S1 = sum|jump|, S2 = sum jump^2, all per 1000 tested
    directional positions, and the mean detected jump."""
    count, s1, s2, jumps, tested = 0, 0.0, 0.0, [], 0
    kernel = np.ones(side) / side
    spread = q if reference is None else reference
    for axis in (0, 1):
        a = np.moveaxis(q, axis, 1)
        r = np.moveaxis(spread, axis, 1)
        m = np.moveaxis(mask, axis, 1).astype(float)
        mean = nd.convolve1d(a, kernel, axis=1, mode="nearest")
        r_mean = nd.convolve1d(r, kernel, axis=1, mode="nearest")
        square = nd.convolve1d(r * r, kernel, axis=1, mode="nearest")
        variance = np.maximum(square - r_mean * r_mean, 0.0) * side / (side - 1)
        valid = nd.convolve1d(m, np.ones(2 * side), axis=1, mode="constant") >= 2 * side - 1e-9
        centre = side // 2
        jump = mean[:, side:] - mean[:, :-side]
        floor = 0.0 if reference is None else sigma_min ** 2
        t = np.abs(jump) / np.sqrt((variance[:, :-side] + variance[:, side:]) / side + floor + 1e-12)
        inside = valid[:, centre:centre + jump.shape[1]]
        hit = inside & (np.abs(jump) >= minimum_jump) & (t >= t_threshold)
        tested += int(inside.sum())
        count += int(hit.sum())
        jumps.append(np.abs(jump[hit]))
        s1 += float(np.abs(jump[hit]).sum())
        s2 += float((jump[hit] ** 2).sum())
    jumps = np.concatenate(jumps)
    scale = 1000.0 / tested if tested else float("nan")
    return count * scale, s1 * scale, s2 * scale, float(jumps.mean()) if jumps.size else 0.0


def flat_noise(q, core):
    residual = (q - nd.gaussian_filter(q, 2.0))[core]
    if residual.size < 256:
        return float("nan")
    return float(1.4826 * np.median(np.abs(residual - np.median(residual))))


def halo(q_out, q_base, zone, ring, radius=8):
    size = 2 * radius + 1
    upper, lower = nd.maximum_filter(q_base, size), nd.minimum_filter(q_base, size)
    overshoot = np.maximum(np.maximum(q_out - upper, lower - q_out), 0.0)[zone]
    deviation = np.abs(nd.gaussian_filter(q_out, 1.0) - nd.gaussian_filter(q_base, 1.0))[ring]
    if not overshoot.size:
        return {"halo_overshoot_p99": float("nan"), "halo_overshoot_max": float("nan"),
                "edge_deviation_p95": float("nan")}
    return {"halo_overshoot_p99": float(np.percentile(overshoot, 99)), "halo_overshoot_max": float(overshoot.max()),
            "edge_deviation_p95": float(np.percentile(deviation, 95)) if deviation.size else float("nan")}


def uv(nits_rgb):
    xyz = nits_rgb @ M2020_TO_XYZ.T
    denominator = xyz[..., 0] + 15.0 * xyz[..., 1] + 3.0 * xyz[..., 2]
    safe = np.where(denominator > 0, denominator, 1.0)
    return np.stack([4.0 * xyz[..., 0] / safe, 9.0 * xyz[..., 1] / safe], axis=-1)


def chroma_hue(out, base, near_neutral=0.005, dark_nits=1.0):
    chromatic = ((base @ WGT) > dark_nits) & (np.hypot(*np.moveaxis(uv(base) - D65_UV, -1, 0)) > near_neutral)
    if not chromatic.any():
        return {"chroma_ratio": float("nan"), "chroma_ratio_p05": float("nan"), "hue_p95_deg": float("nan"),
                "blackened_fraction": float("nan"), "neutralized_fraction": float("nan")}
    lit = (out @ WGT) > dark_nits
    po, pb = uv(out) - D65_UV, uv(base) - D65_UV
    ro, rb = np.hypot(po[..., 0], po[..., 1]), np.hypot(pb[..., 0], pb[..., 1])
    valid = chromatic & lit & (ro > near_neutral / 2)
    ratio = ro[valid] / rb[valid]
    hue = np.degrees(np.arctan2(po[..., 1], po[..., 0]) - np.arctan2(pb[..., 1], pb[..., 0]))
    hue = (hue + 180.0) % 360.0 - 180.0
    return {"chroma_ratio": float(np.median(ratio)) if ratio.size else float("nan"),
            "chroma_ratio_p05": float(np.percentile(ratio, 5)) if ratio.size else float("nan"),
            "hue_p95_deg": float(np.percentile(np.abs(hue[valid]), 95)) if valid.any() else float("nan"),
            "blackened_fraction": float((chromatic & ~lit).sum() / chromatic.sum()),
            "neutralized_fraction": float((chromatic & lit & (ro <= near_neutral / 2)).sum() / chromatic.sum())}


def safety(out, source, peak):
    finite = np.isfinite(out)
    y_source = source @ WGT
    allowed = BRIGHTNESS_BUDGET * REFERENCE_WHITE * y_source.mean()
    added = (out @ WGT).mean() - REFERENCE_WHITE * y_source.mean()
    return {"nonfinite_count": int((~finite).sum()),
            "negative_count": int((out < 0).sum()),
            "max_channel_nits": float(np.nanmax(np.where(finite, out, np.nan))),
            "channel_over_peak_fraction": float((out > peak * 1.0001).any(axis=-1).mean()),
            "budget_use": float(added / allowed) if allowed > 0 else float("nan")}


def frame_metrics(source, out, base, code, peak=1000.0):
    masks = source_masks(source, code)
    q_out, q_base = pq_codes(out), pq_codes(base)
    y_out, y_base = out @ WGT, base @ WGT
    result = {"pixels": int(source.shape[0] * source.shape[1])}
    result.update(safety(out, source, peak))
    result.update(detail_gain(q_out, q_base, masks["texture"]))
    for band in ("shadow", "midtone", "highlight"):
        result[f"detail_gain_s2_{band}"] = detail_gain(q_out, q_base, masks["texture"] & masks[band])["detail_gain_s2"]
    result["flat_step_p99"] = flat_steps(q_out, masks["flat"])
    result["flat_step_p99_base"] = flat_steps(q_base, masks["flat"])
    result["contour_density"], _, _, result["contour_jump"] = coherent_steps(q_out, masks["flat"])
    result["contour_density_base"], _, _, result["contour_jump_base"] = coherent_steps(q_base, masks["flat"])
    (result["contour_ref_density"], result["contour_ref_s1"], result["contour_ref_s2"],
     result["contour_ref_jump"]) = coherent_steps(q_out, masks["flat"], reference=q_base)
    result["flat_noise"] = flat_noise(q_out, masks["flat_core"])
    result["flat_noise_base"] = flat_noise(q_base, masks["flat_core"])
    result.update(halo(q_out, q_base, masks["halo_zone"], masks["ring"]))
    result["drift_mean_nits"] = float(y_out.mean() - y_base.mean())
    result["drift_lowpass_mad_nits"] = float(np.abs(nd.gaussian_filter(y_out, 16.0) - nd.gaussian_filter(y_base, 16.0)).mean())
    result["peak_luminance_nits"] = float(y_out.max())
    result["near_peak_fraction"] = float((y_out >= 0.995 * peak).mean())
    result["mean_ratio"] = float(y_out.mean() / max(y_base.mean(), 1e-9))
    result.update(chroma_hue(out, base))
    result.update({f"mask_{k}": float(v.mean()) for k, v in masks.items()})
    return result


def temporal_flicker(sources, outs, bases):
    """Motion-compensated change of the enhancement residual r = q_out - q_base across a window."""
    means, tails, coverage = [], [], []
    for t in range(len(sources) - 1):
        g0 = np.clip(np.maximum(sources[t] @ WGT, 0.0) ** (1 / 2.4) * 255, 0, 255).astype(np.uint8)
        g1 = np.clip(np.maximum(sources[t + 1] @ WGT, 0.0) ** (1 / 2.4) * 255, 0, 255).astype(np.uint8)
        forward = cv2.calcOpticalFlowFarneback(g0, g1, None, 0.5, 4, 21, 3, 5, 1.1, 0)
        backward = cv2.calcOpticalFlowFarneback(g1, g0, None, 0.5, 4, 21, 3, 5, 1.1, 0)
        h, w = g0.shape
        gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        mx, my = gx + forward[..., 0], gy + forward[..., 1]
        inside = (mx >= 0) & (mx <= w - 1) & (my >= 0) & (my <= h - 1)
        back_at = cv2.remap(backward, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        confident = inside & (np.hypot(forward[..., 0] + back_at[..., 0], forward[..., 1] + back_at[..., 1]) < 0.5)
        coverage.append(float(confident.mean()))
        r0 = (pq_codes(outs[t]) - pq_codes(bases[t])).astype(np.float32)
        r1 = (pq_codes(outs[t + 1]) - pq_codes(bases[t + 1])).astype(np.float32)
        error = np.abs(r0 - cv2.remap(r1, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE))[confident]
        if error.size:
            means.append(float(error.mean()))
            tails.append(float(np.percentile(error, 95)))
    nan = float("nan")
    return {"flicker_mean": float(np.mean(means)) if means else nan,
            "flicker_p95": float(np.mean(tails)) if tails else nan,
            "flicker_coverage": float(np.mean(coverage)) if coverage else nan}
