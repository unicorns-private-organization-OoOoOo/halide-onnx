import numpy as np


W = np.array([.2627002120112671, .6779980715188708, .0593017164698620])
XYZ = np.array([[.636958048, .144616904, .168880975], W, [0, .028072693, 1.060985058]])
WHITE = XYZ @ np.ones(3)
WHITE_UV = np.array([4*WHITE[0], 9*WHITE[1]]) / (WHITE[0]+15*WHITE[1]+3*WHITE[2])
SCHEMA = "rc-preservation/2"


def stats(error, mask=None):
    values = np.asarray(error, dtype=np.float64)
    if mask is not None:
        if np.shape(mask) != values.shape:
            raise ValueError("measurement support shape mismatch")
        values = values[np.asarray(mask, dtype=bool)]
    values = values.ravel()
    if not np.all(np.isfinite(values)):
        raise ValueError("non-finite supported measurement")
    keys = ("mean", "mae", "rms", "abs_p95", "abs_p99", "abs_max", "shortfall", "overshoot")
    if not values.size:
        return {"count": 0, **dict.fromkeys(keys)}
    absolute = np.abs(values)
    return {"count": int(values.size), "mean": float(values.mean()), "mae": float(absolute.mean()),
            "rms": float(np.sqrt(np.mean(values*values))), "abs_p95": float(np.quantile(absolute, .95)),
            "abs_p99": float(np.quantile(absolute, .99)), "abs_max": float(absolute.max()),
            "shortfall": float(np.maximum(-values, 0).mean()), "overshoot": float(np.maximum(values, 0).mean())}


def rgb_nits(value):
    value = np.asarray(value, dtype=np.float64)
    if value.ndim != 3 or value.shape[0] != 3 or not np.all(np.isfinite(value)) or np.any(value < 0):
        raise ValueError("expected finite nonnegative CHW RGB nits")
    return value


def luminance(rgb):
    return np.einsum("c,cyx->yx", W, rgb_nits(rgb))


def pq(y):
    y = np.asarray(y, dtype=np.float64)
    if not np.all(np.isfinite(y)) or np.any(y < 0):
        raise ValueError("invalid luminance for PQ measurement")
    p = (y / 10000)**.1593017578125
    return 1023*((.8359375+18.8515625*p)/(1+18.6875*p))**78.84375


def highpass(q):
    padded = np.pad(q, 1, mode="edge")
    h, w = q.shape
    return sum(q-padded[1+dy:1+dy+h, 1+dx:1+dx+w] for dy in (-1, 0, 1) for dx in (-1, 0, 1)) / 9


def chromaticity(rgb):
    xyz = np.einsum("dc,cyx->dyx", XYZ, rgb_nits(rgb))
    denominator = xyz[0]+15*xyz[1]+3*xyz[2]
    valid = denominator > 0
    uv = np.full((2, *valid.shape), np.nan)
    np.divide(4*xyz[0], denominator, out=uv[0], where=valid)
    np.divide(9*xyz[1], denominator, out=uv[1], where=valid)
    uv -= WHITE_UV[:, None, None]
    return xyz[1], uv, np.linalg.norm(uv, axis=0), valid


def colour(source, baseline, candidate):
    sy, _, sr, sv = chromaticity(source)
    by, buv, br, bv = chromaticity(baseline)
    cy, cuv, cr, cv = chromaticity(candidate)
    if sy.shape != by.shape or sy.shape != cy.shape:
        raise ValueError("colour stage geometry mismatch")
    support = sv & (sy > 1) & (sr > .005)
    count = int(support.sum())

    def partition(y, radius, valid):
        dark = support & (y <= 1)
        neutral = support & (y > 1) & valid & (radius <= .0025)
        hue = support & (y > 1) & valid & (radius > .0025)
        counts = {"darkened": int(dark.sum()), "bright_neutralized": int(neutral.sum()), "hue_valid": int(hue.sum())}
        if sum(counts.values()) != count:
            raise ValueError("unclassified chromatic support")
        return {**counts, "lost_fraction": (counts["darkened"]+counts["bright_neutralized"])/count if count else None}, hue

    baseline_parts, bh = partition(by, br, bv)
    candidate_parts, ch = partition(cy, cr, cv)
    hue_support = bh & ch
    cross = buv[0]*cuv[1]-buv[1]*cuv[0]
    dot = np.sum(buv*cuv, axis=0)
    angle = np.degrees(np.arctan2(np.abs(cross), dot))
    denominator_support = support & bv & (br > .0025)
    ratio_support = denominator_support & cv
    ratio = np.divide(cr, br, out=np.full_like(cr, np.nan), where=ratio_support)
    return {"source_support_pixels": count, "baseline": baseline_parts, "candidate": candidate_parts,
            "ratio_denominator_excluded_pixels": int((support & ~denominator_support).sum()),
            "ratio_undefined_candidate_pixels": int((denominator_support & ~cv).sum()),
            "radius_undefined_pair_pixels": int((support & ~(bv & cv)).sum()),
            "radius_delta": stats(cr-br, support & bv & cv), "chroma_ratio_error": stats(ratio-1, ratio_support),
            "chroma_ratio_p05": float(np.quantile(ratio[ratio_support], .05)) if ratio_support.any() else None,
            "hue_error_degrees": stats(angle, hue_support)}


def structure(source_y, baseline_y, candidate_y, mask=None):
    source = highpass(pq(source_y))
    a, b = highpass(pq(baseline_y)), highpass(pq(candidate_y))
    if source.shape != a.shape or a.shape != b.shape or min(a.shape) < 3:
        raise ValueError("structure geometry mismatch")
    support = np.ones_like(a, dtype=bool) if mask is None else np.asarray(mask, dtype=bool).copy()
    if support.shape != a.shape:
        raise ValueError("structure support shape mismatch")
    support[[0, -1], :] = False
    support[:, [0, -1]] = False
    result = {}
    for name, selected in (("all", support), ("source_textured", support & (np.abs(source) >= 1)),
                           ("source_flat", support & (np.abs(source) < 1))):
        av, bv = a[selected], b[selected]
        energy = float(np.mean(av*av)) if av.size else None
        gain = float(np.dot(av, bv)/np.dot(av, av)) if energy else None
        result[name] = {"residual_error_pq": stats(bv-av), "reference_rms_pq": np.sqrt(energy).item() if energy is not None else None,
                        "correlation_gain": gain,
                        "orthogonal_error_rms_pq": float(np.sqrt(np.mean((bv-gain*av)**2))) if gain is not None else None,
                        "output_residual_rms_pq": float(np.sqrt(np.mean(bv*bv))) if bv.size else None}
    return result


def patch_contrast(baseline_y, candidate_y, regions):
    a, b = pq(baseline_y), pq(candidate_y)
    if a.shape != b.shape:
        raise ValueError("patch geometry mismatch")
    result = {}
    for name, (x0, y0, x1, y1) in regions.items():
        if not (0 <= x0 < x1 <= a.shape[1] and 0 <= y0 < y1 <= a.shape[0]):
            raise ValueError("patch outside image")
        av, bv = a[y0:y1, x0:x1], b[y0:y1, x0:x1]
        before, after = float((av-av.flat[0]).std()), float((bv-bv.flat[0]).std())
        result[name] = {"reference_contrast_pq": before, "candidate_contrast_pq": after,
                        "contrast_ratio": after/before if before else None, "error_pq": stats(bv-av)}
    return result


def temporal(current, previous, dt, motion=(0, 0), support=None, previous_support=None, cut=False):
    current = np.asarray(current, dtype=np.float64)
    if current.ndim != 2 or not np.all(np.isfinite(current)):
        raise ValueError("invalid temporal residual")
    result = {"residual": stats(current, support), "step": None, "rate": None, "reason": None}
    if previous is None or cut:
        result["reason"] = "cut_reset" if cut else "initial_frame"
        return result
    previous = np.asarray(previous, dtype=np.float64)
    if previous.shape != current.shape or not np.all(np.isfinite(previous)) or not np.isfinite(dt) or dt <= 0:
        raise ValueError("invalid previous residual or frame interval")
    dx, dy = motion
    if not isinstance(dx, (int, np.integer)) or not isinstance(dy, (int, np.integer)):
        raise ValueError("only declared integer source translation is supported")
    h, w = current.shape
    if abs(dx) >= w or abs(dy) >= h:
        result["step"], result["rate"] = stats(np.empty(0)), stats(np.empty(0))
        result["reason"] = "no_visible_overlap"
        return result
    now = (slice(max(dy, 0), min(h+dy, h)), slice(max(dx, 0), min(w+dx, w)))
    old = (slice(max(-dy, 0), min(h-dy, h)), slice(max(-dx, 0), min(w-dx, w)))
    visible = np.ones_like(current, dtype=bool) if support is None else np.asarray(support, dtype=bool)
    old_visible = np.ones_like(current, dtype=bool) if previous_support is None else np.asarray(previous_support, dtype=bool)
    if visible.shape != current.shape or old_visible.shape != current.shape:
        raise ValueError("temporal support shape mismatch")
    overlap = visible[now] & old_visible[old]
    delta = current[now]-previous[old]
    result["step"], result["rate"] = stats(delta, overlap), stats(delta/dt, overlap)
    return result


def contamination(clean_baseline_y, dirty_baseline_y, clean_candidate_y, dirty_candidate_y):
    baseline = highpass(pq(dirty_baseline_y))-highpass(pq(clean_baseline_y))
    candidate = highpass(pq(dirty_candidate_y))-highpass(pq(clean_candidate_y))
    if baseline.shape != candidate.shape or min(baseline.shape) < 3:
        raise ValueError("contamination geometry mismatch")
    be, ce = [float(np.mean(x[1:-1, 1:-1]**2)) for x in (baseline, candidate)]
    return {"baseline_response_energy_pq2": be, "candidate_response_energy_pq2": ce,
            "excess_contamination_response_energy_pq2": ce-be,
            "clean_structure": structure(clean_baseline_y, clean_baseline_y, clean_candidate_y)}


def compare(source, baseline, candidate, regions):
    source, baseline, candidate = map(rgb_nits, (source, baseline, candidate))
    if source.shape != baseline.shape or source.shape != candidate.shape:
        raise ValueError("comparison geometry mismatch")
    sy, by, cy = map(luminance, (source, baseline, candidate))
    masks = {"all": np.ones_like(sy, dtype=bool), "source_shadow": sy < 203*.2**2.4,
             "source_midtone": (sy >= 203*.35**2.4) & (sy <= 203*.75**2.4), "source_highlight": sy > 203*.85**2.4}
    return {"rgb_error_nits": stats(candidate-baseline),
            "Y_error_nits": {key: stats(cy-by, mask) for key, mask in masks.items()},
            "colour": colour(source, baseline, candidate), "structure": structure(sy, by, cy),
            "patches": patch_contrast(by, cy, regions)}


def attribution(source, formed, guarded, decoded_plain, decoded_guarded, regions):
    result = {"schema": SCHEMA, "units": "linear BT2020 RGB/Y nits; absolute PQ luminance codes for structure", "stages": {}}
    for name, baseline, candidate in (("guard", formed, guarded), ("unguarded420", formed, decoded_plain),
                                      ("delivered_guard", decoded_plain, decoded_guarded), ("total_delivery", formed, decoded_guarded)):
        result["stages"][name] = compare(source, baseline, candidate, regions)
    result["source_relative_diagnostics"] = {"formed": compare(source, source, formed, regions),
                                             "delivered": compare(source, source, decoded_guarded, regions)}
    result["source_relative_scope"] = "includes intended tone/chroma/PTW changes; differences are not automatically defects"
    return result
