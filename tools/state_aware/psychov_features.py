"""PsychoV-inspired source-relative Stockman LMS/A2 diagnostics for Loupe.

Pure feature module. No tonemapper, no Mean-A2 response replacement, no
native maths changes. All anchors are frozen display-referred references;
candidate images NEVER supply their own adapted white.

Coordinate provenance (pinned, see docs/research/psychov30-review.md):
- Stockman/CVRL 2-degree XYZ->LMS fit ``M`` and Yf weights ``(c_L, c_M)``
  are taken from the reviewed snapshot equations (review section 1),
  attributed to Carlos Lopez, MIT, RenoDX ``psychov/test30.hlsl``.
- CAT16 and BT.2020/BT.709 primaries matrices are standard published
  colorimetry (CIECAM02; ITU-R BT.2020-2 / BT.709-6), not copied code.
- The fixed display-referred anchor B=0.18 in 1=203-nit working units is
  our own documented convention (review section 3.1 proposal), not a
  calibrated adaptation claim.

Working-pixel convention: linear BT.2020 RGB in nits, exactly as produced
by ``loupe.hdr_to_linear`` / ``loupe.sdr_to_linear``.
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np

try:
    from threadpoolctl import threadpool_limits
except ImportError:  # pragma: no cover
    threadpool_limits = None

# --- Pinned constants -------------------------------------------------------
# Stockman/CVRL 2-degree fit, review section 1, eq. for l = M B709(E x).
M_STOCKMAN = np.array([
    [0.2670502843, 0.8471990146, -0.0347041661],
    [-0.3870688241, 1.1654299359, 0.1030228670],
    [0.0267277940, -0.0272913167, 0.5333267258],
])
C_L = 0.68990272
C_M = 0.34832189

# Fixed display-referred anchor: B=0.18 in 1=203-nit units.
B_ANCHOR = 0.18
NIT_WHITE = 203.0

# Standard colorimetry (CIECAM02 CAT16; ITU-R BT.2020-2 primaries, D65).
M_CAT16 = np.array([
    [0.401288, 0.650173, -0.051461],
    [-0.250268, 1.204414, 0.045854],
    [-0.002079, 0.048952, 0.953127],
])
M_CAT16_INV = np.linalg.inv(M_CAT16)
M_BT2020_TO_XYZ = np.array([
    [0.636958, 0.144617, 0.168881],
    [0.262700, 0.677998, 0.059302],
    [0.000000, 0.028073, 1.060985],
])
M_XYZ_TO_BT2020 = np.linalg.inv(M_BT2020_TO_XYZ)

# D65 white derived from the working RGB neutral: M_BT2020_TO_XYZ @ ones.
# This keeps q=r=1 exact at the 36.54-nit neutral instead of disagreeing
# with the primaries matrix via separately rounded XYZ constants.
D65_XYZ = M_BT2020_TO_XYZ @ np.ones(3)
# Anchor lives in NITS to match working pixels: 0.18 * 203 = 36.54 nits D65.
ANCHOR_LMS_D65 = (B_ANCHOR * NIT_WHITE) * (M_STOCKMAN @ D65_XYZ)
_YF_UNIT_WHITE = C_L * (M_STOCKMAN @ D65_XYZ)[0] + C_M * (M_STOCKMAN @ D65_XYZ)[1]
YF_ANCHOR = (B_ANCHOR * NIT_WHITE) * _YF_UNIT_WHITE
TARGET_PEAK = 1000.0

# Numerical floors (documented, not perceptual claims).
EPS_R = 1e-6       # dark floor for chi normalization
EPS_CHI = 1e-4     # chi regularization in log ratios
R_CHROMA_MIN = 1e-3  # minimum r for a chromatic verdict
RHO_CHROMA_MIN = 1e-4  # minimum rho (anchor-relative) for defined hue

# Fixed ordered ML feature names. Aggregate-value columns carry ``_avail``
# flags (1.0 valid / 0.0 missing); the raw slot holds 0.0 when missing, which
# is documented NOT to mean zero error. Width coordinated with AblationRunner.
AGGREGATE_FEATURES = (
    "chi_med_growth",
    "chi_p95_growth",
    "chi_skin_growth",
    "chi_sky_growth",
    "nearwhite_vec",
    "nearwhite_chi_abs",
    "skin_dtheta_med",
    "skin_dtheta_p95",
    "sky_dtheta_med",
    "yf_place_dark",
    "yf_place_mid",
    "yf_place_high",
    "overrange_frac",
    "overrange_mean",
    "chi_med_growth_scenenorm",
    "nearwhite_vec_scenenorm",
)
FEATURE_NAMES = tuple(
    [n for pair in ((v, v + "_avail") for v in AGGREGATE_FEATURES) for n in pair]
)


def _lms_of_bt2020(rgb_nits):
    """Linear BT.2020 RGB (nits) -> Stockman LMS."""
    xyz = rgb_nits @ M_BT2020_TO_XYZ.T
    return xyz @ M_STOCKMAN.T


def _q_r(lms, anchor):
    anchor = np.asarray(anchor, dtype=np.float64)
    yf_a = C_L * anchor[0] + C_M * anchor[1]
    q = lms / anchor
    yf = C_L * lms[..., 0] + C_M * lms[..., 1]
    r = yf / yf_a
    return q, r, yf


def _opponent(q):
    d = q[..., 0] - q[..., 1]
    t = 2.0 * q[..., 2] - q[..., 0] - q[..., 1]
    x = d / math.sqrt(2.0)
    z = t / math.sqrt(6.0)
    rho = np.hypot(x, z)
    return x, z, rho, d, t


def _chi(rho, r):
    return rho / np.maximum(r, EPS_R)


def cat16_white_to_stockman_anchor(white_cat16_unit_y):
    """Unit-CIE-Y CAT16 ShotWhite -> Stockman LMS anchor at B_ANCHOR.

    Correct path: CAT16 inverse -> XYZ -> Stockman; never feed CAT16
    values to Stockman component division (review section 3.1).
    """
    w = np.asarray(white_cat16_unit_y, dtype=np.float64)
    xyz = M_CAT16_INV @ w
    xyz = xyz / xyz[1]
    return (B_ANCHOR * NIT_WHITE) * (M_STOCKMAN @ xyz)


def estimate_source_neutral_mean(ref_nits, white_mask):
    """Frozen source-neutral-mean chromaticity (ablation, NOT ShotWhite).

    Mean XYZ of source white-mask pixels, normalized to Y=1, carried in
    CAT16 (unit-Y). This has no ShotWhite held/log-domain state and its
    second return is the valid-pixel fraction (coverage), NOT confidence.
    Returns (white_cat16, coverage) or (None, 0.0).
    """
    total = white_mask.size
    if not bool(white_mask.any()):
        return None, 0.0
    xyz = ref_nits[white_mask] @ M_BT2020_TO_XYZ.T
    finite = np.isfinite(xyz).all(axis=1) & (xyz[:, 1] > 0)
    if not bool(finite.any()):
        return None, 0.0
    mean_xyz = xyz[finite].mean(axis=0)
    if not (np.isfinite(mean_xyz).all() and mean_xyz[1] > 0):
        return None, 0.0
    unit = mean_xyz / mean_xyz[1]
    return M_CAT16 @ unit, float(finite.sum()) / float(total)


def purity_scale(q, r, delta):
    """Isolated fixed-Yf purity operator: q' = r + delta (q - r).

    Preserves Yf exactly in real arithmetic; opponent direction preserved
    for delta > 0; chi scales by delta (review section 1, eq. purity).
    """
    r1 = r[..., None]
    return r1 + delta * (q - r1)


def hue_rotate_q(q, r, anchor, dtheta):
    """Fixed-(r, rho) hue rotation by dtheta radians (review section 3.3).

    Reconstructs q from rotated (D, T) with
    q_M = r - aL D, q_L = r + aM D,
    q_S = r + T/2 - (aL - aM) D / 2, where a_i = c_i a_i / Yf(a).
    """
    a = np.asarray(anchor, dtype=np.float64)
    yf_a = C_L * a[0] + C_M * a[1]
    al = C_L * a[0] / yf_a
    am = C_M * a[1] / yf_a
    x, z, rho, _, _ = _opponent(q)
    theta = np.arctan2(z, x) + dtheta
    d = math.sqrt(2.0) * rho * np.cos(theta)
    t = math.sqrt(6.0) * rho * np.sin(theta)
    rr = np.asarray(r, dtype=np.float64)
    out = np.empty_like(q)
    out[..., 0] = rr + am * d
    out[..., 1] = rr - al * d
    out[..., 2] = rr + t / 2.0 - (al - am) * d / 2.0
    return out


def _circ_med(values):
    if values.size == 0:
        return float("nan")
    wrapped = (values + math.pi) % (2.0 * math.pi) - math.pi
    return float(np.median(wrapped))


def _safe_med(values):
    return float(np.median(values)) if values.size else float("nan")


def _safe_p95(values):
    return float(np.quantile(values, 0.95)) if values.size else float("nan")


def _valid_intensity(q_out, r_out, q_src, r_src):
    """Pixels with finite positive cones and usable level on both sides.

    Neutrals INCLUDED: white-tint and Yf-placement measurements use this.
    """
    return (
        np.isfinite(q_out).all(axis=-1) & np.isfinite(q_src).all(axis=-1)
        & np.isfinite(r_out) & np.isfinite(r_src)
        & (q_out.min(axis=-1) > 0) & (q_src.min(axis=-1) > 0)
        & (r_out > R_CHROMA_MIN) & (r_src > R_CHROMA_MIN)
    )


def _valid_core(q_out, r_out, q_src, r_src):
    """Chromatic subset of :func:`_valid_intensity` with defined hue both sides.

    Undefined hue is excluded ONLY from angle statistics.

    Negative/near-zero cones and undefined hue are EXCLUDED (counted in
    diagnostics), never reported as zero error.
    """
    ok = (
        np.isfinite(q_out).all(axis=-1) & np.isfinite(q_src).all(axis=-1)
        & np.isfinite(r_out) & np.isfinite(r_src)
        & (q_out.min(axis=-1) > 0) & (q_src.min(axis=-1) > 0)
        & (r_out > R_CHROMA_MIN) & (r_src > R_CHROMA_MIN)
    )
    _, _, rho_out, _, _ = _opponent(q_out)
    _, _, rho_src, _, _ = _opponent(q_src)
    ok = ok & (rho_out > RHO_CHROMA_MIN) & (rho_src > RHO_CHROMA_MIN)
    return ok, rho_out, rho_src


def extract_candidate_features(cand_nits, ref_nits, masks, shot_white=None):
    """Fixed-order finite feature vector + availability/count diagnostics.

    ``cand_nits``/``ref_nits`` are linear BT.2020 RGB in nits with matched
    geometry; ``masks`` is the source-derived ``loupe.regions`` dict shared
    across all candidates of the shot. ``shot_white`` is an optional
    (white_cat16, confidence) pair from :func:`estimate_shot_white_chroma`
    on the SOURCE frame; the candidate's own white is never used.
    """
    masks = masks or {}
    skin_m = np.asarray(masks.get("skin", np.zeros(ref_nits.shape[:2], bool)), bool)
    sky_m = np.asarray(masks.get("sky", np.zeros(ref_nits.shape[:2], bool)), bool)
    white_m = np.asarray(masks.get("white", np.zeros(ref_nits.shape[:2], bool)), bool)

    lms_c = _lms_of_bt2020(cand_nits)
    lms_s = _lms_of_bt2020(ref_nits)
    anchor = ANCHOR_LMS_D65
    q_c, r_c, yf_c = _q_r(lms_c, anchor)
    q_s, r_s, yf_s = _q_r(lms_s, anchor)

    ok_i = _valid_intensity(q_c, r_c, q_s, r_s)
    ok_h, rho_c, rho_s = _valid_core(q_c, r_c, q_s, r_s)
    diag = {
        "n_total": int(r_c.size),
        "n_valid_intensity": int(ok_i.sum()),
        "n_valid_hue": int(ok_h.sum()),
        "n_excluded": int(r_c.size - ok_i.sum()),
        "skin_valid": int((ok_h & skin_m).sum()),
        "sky_valid": int((ok_h & sky_m).sum()),
        "white_valid": int((ok_i & white_m).sum()),
        "skin_any": bool(skin_m.any()),
        "sky_any": bool(sky_m.any()),
        "white_any": bool(white_m.any()),
        "scenenorm_available": False,
        "scenenorm_coverage": 0.0,
    }

    chi_c = _chi(rho_c, r_c)
    chi_s = _chi(rho_s, r_s)
    # Purity growth: source must be chromatic (intensity-valid + source chi
    # above floor); the candidate may go neutral (colour loss is a finite
    # negative growth, not "unavailable"). Angles still need both chromatic.
    ok_p = ok_i & (chi_s > EPS_CHI)
    log_growth = np.full(r_c.shape, np.nan)
    log_growth[ok_p] = np.log((chi_c[ok_p] + EPS_CHI) / (chi_s[ok_p] + EPS_CHI))
    diag["n_valid_purity"] = int(ok_p.sum())
    diag["n_lost_chroma"] = int((ok_p & (chi_c <= EPS_CHI)).sum())
    diag["n_new_chroma"] = int((ok_i & (chi_s <= EPS_CHI) & (chi_c > EPS_CHI)).sum())
    ok_h_src = ok_h  # both-side chromatic, for angle stats

    x_c, z_c, _, _, _ = _opponent(q_c)
    x_s, z_s, _, _, _ = _opponent(q_s)
    vec = np.full(r_c.shape, np.nan)
    vec[ok_i] = np.hypot(x_c[ok_i] / np.maximum(r_c[ok_i], EPS_R)
                          - x_s[ok_i] / np.maximum(r_s[ok_i], EPS_R),
                          z_c[ok_i] / np.maximum(r_c[ok_i], EPS_R)
                          - z_s[ok_i] / np.maximum(r_s[ok_i], EPS_R))
    dtheta = np.full(r_c.shape, np.nan)
    dtheta[ok_h] = np.arctan2(x_s[ok_h] * z_c[ok_h] - z_s[ok_h] * x_c[ok_h],
                              x_s[ok_h] * x_c[ok_h] + z_s[ok_h] * z_c[ok_h])

    g = log_growth[ok_p]
    f_chi_med = _safe_med(g)
    f_chi_p95 = _safe_p95(g)
    skin_h = ok_h & skin_m
    sky_h = ok_h & sky_m
    skin_p = ok_p & skin_m
    sky_p = ok_p & sky_m
    white_i = ok_i & white_m
    f_chi_skin = _safe_med(log_growth[skin_p])
    f_chi_sky = _safe_med(log_growth[sky_p])
    diag["skin_valid_purity"] = int(skin_p.sum())
    diag["sky_valid_purity"] = int(sky_p.sum())
    f_nw_vec = _safe_med(vec[white_i])
    f_nw_chi = _safe_med(np.abs(chi_c[white_i] - chi_s[white_i]))
    f_skin_dt = _circ_med(dtheta[skin_h])
    f_skin_dt95 = _safe_p95(np.abs(dtheta[skin_h]))
    f_sky_dt = _circ_med(dtheta[sky_h])

    yf_ratio = np.full(r_c.shape, np.nan)
    yf_ratio[ok_i] = np.log2((yf_c[ok_i] + 1e-9) / (yf_s[ok_i] + 1e-9))
    dark = ok_i & (r_s < 0.25)
    mid = ok_i & (r_s >= 0.25) & (r_s <= 4.0)
    high = ok_i & (r_s > 4.0)
    f_yf_dark = _safe_med(yf_ratio[dark])
    f_yf_mid = _safe_med(yf_ratio[mid])
    f_yf_high = _safe_med(yf_ratio[high])

    # Over-range overflow diagnostic at the explicit TARGET_PEAK (default
    # 1000 nits). NOT an exact A2 gamut projection distance.
    lo = np.maximum(-cand_nits, 0.0).max(axis=-1)
    hi = np.maximum(cand_nits - TARGET_PEAK, 0.0).max(axis=-1)
    viol = np.maximum(lo, hi)
    finite_viol = np.isfinite(viol)
    f_viol_frac = float(((viol > 0) & finite_viol).mean()) if finite_viol.any() else float("nan")
    f_viol_mean = float(viol[finite_viol].mean()) if finite_viol.any() else float("nan")

    # Optional source-neutral-mean path (ablation, NOT ShotWhite): same
    # algebra under the source-derived neutral anchor (CAT16 inverse ->
    # XYZ -> Stockman). D65 features above always retained.
    f_chi_scene = float("nan")
    f_nw_scene = float("nan")
    if shot_white is not None and shot_white[0] is not None and shot_white[1] > 0:
        anchor_scene = cat16_white_to_stockman_anchor(shot_white[0])
        if bool(np.isfinite(anchor_scene).all() and (anchor_scene > 0).all()):
            diag["scenenorm_available"] = True
            diag["scenenorm_coverage"] = float(shot_white[1])
            q_c2, r_c2, _ = _q_r(lms_c, anchor_scene)
            q_s2, r_s2, _ = _q_r(lms_s, anchor_scene)
            ok_i2 = _valid_intensity(q_c2, r_c2, q_s2, r_s2)
            ok_h2, rho_c2, rho_s2 = _valid_core(q_c2, r_c2, q_s2, r_s2)
            chi_s2 = _chi(rho_s2, r_s2)
            ok_p2 = ok_i2 & (chi_s2 > EPS_CHI)
            g2 = np.log((_chi(rho_c2, r_c2)[ok_p2] + EPS_CHI)
                        / (chi_s2[ok_p2] + EPS_CHI))
            f_chi_scene = _safe_med(g2)
            x_c2, z_c2, _, _, _ = _opponent(q_c2)
            x_s2, z_s2, _, _, _ = _opponent(q_s2)
            vec2 = np.full(r_c2.shape, np.nan)
            vec2[ok_i2] = np.hypot(
                x_c2[ok_i2] / np.maximum(r_c2[ok_i2], EPS_R)
                - x_s2[ok_i2] / np.maximum(r_s2[ok_i2], EPS_R),
                z_c2[ok_i2] / np.maximum(r_c2[ok_i2], EPS_R)
                - z_s2[ok_i2] / np.maximum(r_s2[ok_i2], EPS_R))
            f_nw_scene = _safe_med(vec2[ok_i2 & white_m])
            diag["n_valid_scenenorm"] = int(ok_i2.sum())

    raw = [
        f_chi_med, f_chi_p95, f_chi_skin, f_chi_sky, f_nw_vec, f_nw_chi,
        f_skin_dt, f_skin_dt95, f_sky_dt, f_yf_dark, f_yf_mid, f_yf_high,
        f_viol_frac, f_viol_mean, f_chi_scene, f_nw_scene,
    ]
    # ML contract: finite vector, 0.0 placeholder + _avail flag for missing;
    # diagnostics carry null raw values + valid counts. 0.0 is NOT zero error.
    feats = []
    for v in raw:
        feats += [0.0 if not np.isfinite(v) else float(v),
                  1.0 if np.isfinite(v) else 0.0]
    feats = np.array(feats, dtype=np.float64)
    assert feats.shape == (2 * len(AGGREGATE_FEATURES),) == (len(FEATURE_NAMES),)
    assert bool(np.isfinite(feats).all())
    diag["raw"] = [float(v) if np.isfinite(v) else None for v in raw]
    return feats, diag


def extract_psychov_artifact(manifest, progress=None):
    """Build the keyed feature artifact for every v5 decision.

    Mirrors ``loupe.pixel_design`` frame handling (same masks, same 3
    frames, same damage operators applied via ``loupe.damage`` for
    feature-only comparison) but emits only this module's scores.
    No model fitting here.
    """
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import loupe as loupe_mod

    decisions = []

    def note(phase, **kw):
        if progress is not None:
            progress(phase, **kw)

    for index, row in enumerate(manifest["pairs"]):
        note("psychov_pairs", completed=index, total=len(manifest["pairs"]))
        arrays = {s: np.load(row[s]["array"], allow_pickle=False) for s in ("A", "B", "S")}
        feats, diags = [], []
        for a, b, s in zip(arrays["A"], arrays["B"], arrays["S"]):
            ref = loupe_mod.sdr_to_linear(s)
            masks = loupe_mod.regions(ref)
            sw = estimate_source_neutral_mean(ref, masks.get("white"))
            fa, da = extract_candidate_features(loupe_mod.hdr_to_linear(a), ref, masks, sw)
            fb, db = extract_candidate_features(loupe_mod.hdr_to_linear(b), ref, masks, sw)
            feats.append([fa, fb])
            diags.append([da, db])
        stacked = np.array(feats)  # (frames, 2, 32): value,avail interleaved
        vals = stacked[:, :, 0::2]
        av = stacked[:, :, 1::2]
        mean_vals = np.nanmean(np.where(av > 0, vals, np.nan), axis=0)
        mean_vals = np.where(np.isfinite(mean_vals), mean_vals, 0.0)
        mean_av = av.mean(axis=0)
        out = np.empty_like(stacked[0])
        out[:, 0::2] = mean_vals
        out[:, 1::2] = mean_av
        decisions.append({"id": row["id"],
                          "candidates": ["A", "B"],
                          "features": [out[0].tolist(), out[1].tolist()],
                          "diagnostics": diags})
    note("psychov_pairs", completed=len(manifest["pairs"]), total=len(manifest["pairs"]))

    for index, slider in enumerate(manifest["sliders"]):
        note("psychov_sliders", completed=index, total=len(manifest["sliders"]))
        ref_frames = np.load(slider["S"]["array"], allow_pickle=False)
        refs = [loupe_mod.sdr_to_linear(f) for f in ref_frames]
        masks = [loupe_mod.regions(r) for r in refs]
        sws = [estimate_source_neutral_mean(r, m.get("white")) for r, m in zip(refs, masks)]
        vectors = {}
        for level, cached in slider["levels"].items():
            hdr_frames = np.load(cached["array"], allow_pickle=False)
            vecs = [extract_candidate_features(loupe_mod.hdr_to_linear(h), r, m, sw)[0]
                    for h, r, m, sw in zip(hdr_frames, refs, masks, sws)]
            stacked = np.array(vecs)
            vals = stacked[:, 0::2]
            av = stacked[:, 1::2]
            mv = np.nanmean(np.where(av > 0, vals, np.nan), axis=0)
            mv = np.where(np.isfinite(mv), mv, 0.0)
            out = np.empty(stacked.shape[1])
            out[0::2] = mv
            out[1::2] = av.mean(axis=0)
            vectors[float(level)] = out
        chosen = float(slider["record"]["chosen_level"])
        alternatives = sorted(vectors)
        decisions.append({"id": "slider/%s" % slider["record"]["shot"],
                          "candidates": [str(v) for v in alternatives],
                          "features": [vectors[v].tolist() for v in alternatives],
                          "diagnostics": {"levels": alternatives}})
    note("psychov_sliders", completed=len(manifest["sliders"]), total=len(manifest["sliders"]))

    for index, shot in enumerate(manifest["shots"]):
        note("psychov_damage", completed=index, total=len(manifest["shots"]))
        hdr = np.load(shot["H"]["array"], allow_pickle=False)
        sdr = np.load(shot["S"]["array"], allow_pickle=False)
        rows = {n: [] for n in loupe_mod.DAMAGE_NAMES}
        for h, s in zip(hdr, sdr):
            clean, ref = loupe_mod.hdr_to_linear(h), loupe_mod.sdr_to_linear(s)
            masks = loupe_mod.regions(ref)
            sw = estimate_source_neutral_mean(ref, masks.get("white"))
            base, _ = extract_candidate_features(clean, ref, masks, sw)
            clean_self, _ = extract_candidate_features(clean, clean, masks, sw)
            for name in loupe_mod.DAMAGE_NAMES:
                changed, reason = loupe_mod.damage(clean, name, masks)
                if changed is None:
                    rows[name].append(None)
                    continue
                f, _ = extract_candidate_features(changed, ref, masks, sw)
                rows[name].append((base, f, clean_self,
                                   extract_candidate_features(changed, clean, masks, sw)[0]))
        for name in loupe_mod.DAMAGE_NAMES:
            kept = [r for r in rows[name] if r is not None]
            if not kept:
                continue
            def _agg(rows):
                st = np.array(rows)
                v, a = st[:, 0::2], st[:, 1::2]
                mv = np.nanmean(np.where(a > 0, v, np.nan), axis=0)
                mv = np.where(np.isfinite(mv), mv, 0.0)
                o = np.empty(st.shape[1])
                o[0::2] = mv
                o[1::2] = a.mean(axis=0)
                return o
            a = _agg([r[0] for r in kept])
            b = _agg([r[1] for r in kept])
            decisions.append({"id": "damage/%s/%s" % (shot["id"], name),
                              "candidates": ["clean", "damaged"],
                              "features": [a.tolist(), b.tolist()],
                              "diagnostics": {"damage": name}})
    note("psychov_damage", completed=len(manifest["shots"]), total=len(manifest["shots"]))

    import hashlib as _hl
    def _sha(path):
        try:
            return _hl.sha256(Path(path).read_bytes()).hexdigest()
        except OSError:
            return None
    provenance = {
        "stockman": "review eq M, c_L/c_M; Lopez MIT RenoDX psychov/test30.hlsl snapshot",
        "cat16_bt2020": "standard CIECAM02 / ITU-R BT.2020-2 D65 matrices",
        "d65_white": "derived M_BT2020_TO_XYZ @ ones (working-RGB neutral), not rounded XYZ literals",
        "anchor": "36.54 nits = 0.18*203 D65 Stockman LMS; scenenorm optional source-derived",
        "scene_white": ("source-neutral-mean ablation (mean source white-mask XYZ, Y=1, "
                        "CAT16 carry); NOT ShotWhite, no held/log-domain state; "
                        "second return is coverage, not confidence"),
        "masks": "loupe.regions on source SDR, shared across candidates",
        "frames": "same 3 cached frames, per-feature valid-frame mean; damage via loupe.damage feature-only",
        "target_peak": TARGET_PEAK,
        "module_sha256": _sha(Path(__file__).resolve()),
    }
    return {"feature_names": list(FEATURE_NAMES), "decisions": decisions,
            "provenance": provenance}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True,
                        help="v5 pixel cache dir holding manifest.json")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    import os
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    if threadpool_limits is not None:
        threadpool_limits(limits=max(1, args.threads))
    import hashlib as _hl
    import time as _time
    manifest_bytes = (args.cache / "manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    t0 = _time.time()
    def _progress(phase, **kw):
        line = {"phase": phase, **kw}
        print(json.dumps(line), flush=True)
    artifact = extract_psychov_artifact(manifest, progress=_progress)
    prov = artifact["provenance"]
    prov["manifest_sha256"] = _hl.sha256(manifest_bytes).hexdigest()
    try:
        prov["choice_data_sha256"] = _hl.sha256(
            (args.cache / "choice-data.json").read_bytes()).hexdigest()
    except OSError:
        prov["choice_data_sha256"] = None
    prov["seconds"] = _time.time() - t0
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(artifact, indent=1, allow_nan=False), encoding="utf-8")
    print(json.dumps({"phase": "done", "decisions": len(artifact["decisions"]),
                      "out": str(args.out), "seconds": prov["seconds"]}), flush=True)


if __name__ == "__main__":
    main()
