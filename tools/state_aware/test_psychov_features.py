"""Focused tests for psychov_features: algebra invariants, no-GPU, no-G reads."""
import math
import unittest

import numpy as np

from psychov_features import (
     ANCHOR_LMS_D65,
     AGGREGATE_FEATURES,
     B_ANCHOR,
     FEATURE_NAMES,
     NIT_WHITE,
     TARGET_PEAK,
     _lms_of_bt2020,
     _opponent,
     _q_r,
     cat16_white_to_stockman_anchor,
     estimate_source_neutral_mean,
     extract_candidate_features,
     hue_rotate_q,
     purity_scale,
)


def _neutral_frame(n=16, nits=36.54):
    return np.full((n, n, 3), nits, dtype=np.float64)


def _masks(n=16):
    m = np.zeros((n, n), bool)
    m[2:10, 2:10] = True
    return {"skin": m, "sky": m, "neutral": m, "white": m, "face_count": 0}


def _val(feats, name):
    i = FEATURE_NAMES.index(name)
    return feats[i], feats[i + 1]


class TestPsychovFeatures(unittest.TestCase):
    def test_anchor_neutral_gives_unit_qr(self):
        # Exact anchor-level neutral D65 -> q = r = 1. Uses the same
        # B_ANCHOR*NIT_WHITE product as the module (0.18*203 is not exact
        # in binary, so the 36.54 literal would differ by ~1 ulp).
        w = np.full((2, 2, 3), B_ANCHOR * NIT_WHITE)
        q, r, _ = _q_r(_lms_of_bt2020(w), ANCHOR_LMS_D65)
        np.testing.assert_allclose(q, 1.0, rtol=1e-9)
        np.testing.assert_allclose(r, 1.0, rtol=1e-9)

    def test_neutral_identity_raw_zero(self):
        ref = _neutral_frame()
        feats, diag = extract_candidate_features(ref, ref, _masks())
        self.assertEqual(len(feats), len(FEATURE_NAMES))
        self.assertTrue(bool(np.isfinite(feats).all()))
        # Neutral 36.54 nits sits at r=1 (mid band): dark/high bands are
        # correctly empty -> 0.0 value + 0.0 avail, not fake zero error.
        # Exact neutral has undefined hue, so chi growth + angle features
        # are also correctly unavailable; tint/Yf/overrange use intensity.
        populated = {"nearwhite_vec", "nearwhite_chi_abs",
                     "yf_place_mid", "overrange_frac", "overrange_mean"}
        for name in AGGREGATE_FEATURES:
            if name.endswith("scenenorm"):
                v, a = _val(feats, name)
                self.assertEqual((v, a), (0.0, 0.0))
                continue
            v, a = _val(feats, name)
            if name in populated:
                self.assertEqual((v, a), (0.0, 1.0), name)
            else:
                self.assertEqual((v, a), (0.0, 0.0), name)

    def test_custom_anchor_r_normalization(self):
        rng = np.random.default_rng(3)
        rgb = rng.uniform(10, 100, size=(4, 4, 3))
        anchor2 = 2.0 * ANCHOR_LMS_D65
        q1, r1, _ = _q_r(_lms_of_bt2020(rgb), ANCHOR_LMS_D65)
        q2, r2, _ = _q_r(_lms_of_bt2020(rgb), anchor2)
        np.testing.assert_allclose(q2, q1 / 2.0, rtol=1e-12)
        np.testing.assert_allclose(r2, r1 / 2.0, rtol=1e-12)

    def test_positive_intensity_scaling_invariance(self):
        rng = np.random.default_rng(0)
        ref = rng.uniform(5, 120, size=(16, 16, 3))
        feats_a, _ = extract_candidate_features(2.0 * ref, ref, _masks())
        for n in ("chi_med_growth", "chi_p95_growth", "chi_skin_growth",
                  "chi_sky_growth", "nearwhite_vec"):
            v, a = _val(feats_a, n)
            self.assertEqual(a, 1.0, n)
            self.assertLess(abs(v), 0.05, n)

    def test_fixed_yf_purity_monotonicity(self):
        rng = np.random.default_rng(1)
        rgb = rng.uniform(10, 100, size=(8, 8, 3))
        q, r, _ = _q_r(_lms_of_bt2020(rgb), ANCHOR_LMS_D65)
        _, _, rho, _, _ = _opponent(q)
        chi0 = rho / np.maximum(r, 1e-6)
        for delta in (1.0, 2.0, 4.0):
            qp = purity_scale(q, r, delta)
            _, _, rhop, _, _ = _opponent(qp)
            chip = rhop / np.maximum(r, 1e-6)
            np.testing.assert_allclose(chip, delta * chi0, rtol=1e-9)

    def test_hue_rotation_moves_dtheta_not_rho(self):
        rng = np.random.default_rng(2)
        rgb = rng.uniform(10, 100, size=(8, 8, 3))
        q, r, _ = _q_r(_lms_of_bt2020(rgb), ANCHOR_LMS_D65)
        _, _, rho, _, _ = _opponent(q)
        rot = hue_rotate_q(q, r, ANCHOR_LMS_D65, math.radians(5.0))
        _, _, rho2, _, _ = _opponent(rot)
        np.testing.assert_allclose(rho2, rho, rtol=1e-9)

    def test_cat16_anchor_positive(self):
        anchor = cat16_white_to_stockman_anchor(np.array([0.9, 1.0, 1.1]))
        self.assertTrue(bool((anchor > 0).all() and np.isfinite(anchor).all()))

    def test_neutral_white_participates_in_tint(self):
        ref = _neutral_frame()
        feats, diag = extract_candidate_features(ref, ref, _masks())
        self.assertGreater(diag["white_valid"], 0)
        v, a = _val(feats, "nearwhite_vec")
        self.assertEqual((v, a), (0.0, 1.0))

    def test_missing_mask_finite_with_zero_avail(self):
        ref = _neutral_frame()
        empty = {"skin": np.zeros((16, 16), bool), "sky": np.zeros((16, 16), bool),
                 "neutral": np.zeros((16, 16), bool), "white": np.zeros((16, 16), bool),
                 "face_count": 0}
        feats, diag = extract_candidate_features(ref, ref, empty)
        self.assertTrue(bool(np.isfinite(feats).all()))
        for name in ("chi_skin_growth", "chi_sky_growth", "nearwhite_vec",
                     "skin_dtheta_med", "sky_dtheta_med"):
            v, a = _val(feats, name)
            self.assertEqual(a, 0.0, name)
            self.assertEqual(v, 0.0, name)
        self.assertEqual(diag["skin_valid"], 0)

    def test_source_neutral_mean_coverage(self):
        ref = _neutral_frame(nits=50.0)
        white, cov = estimate_source_neutral_mean(ref, _masks()["white"])
        self.assertIsNotNone(white)
        self.assertGreater(cov, 0.0)
        none, cov0 = estimate_source_neutral_mean(ref, np.zeros((16, 16), bool))
        self.assertIsNone(none)
        self.assertEqual(cov0, 0.0)

    def test_overrange_uses_target_peak(self):
        self.assertEqual(TARGET_PEAK, 1000.0)
        hot = np.full((8, 8, 3), 2000.0)
        ref = _neutral_frame(n=8)
        feats, _ = extract_candidate_features(hot, ref, _masks(n=8))
        v, a = _val(feats, "overrange_frac")
        self.assertEqual((v, a), (1.0, 1.0))

    def test_colour_loss_is_negative_growth_not_unavailable(self):
        # Saturated source -> neutral candidate at same Yf: finite negative
        # purity growth, undefined hue; neutral source -> growth unavailable.
        rng = np.random.default_rng(7)
        src = rng.uniform(20, 120, size=(12, 12, 3))
        src[..., 0] *= 2.0  # saturate: chromatic source
        q_s, r_s, yf_s = _q_r(_lms_of_bt2020(src), ANCHOR_LMS_D65)
        # Neutral candidate at same per-pixel Yf.
        lms_s = _lms_of_bt2020(src)
        yf = 0.68990272 * lms_s[..., 0] + 0.34832189 * lms_s[..., 1]
        yf_w = 0.68990272 * ANCHOR_LMS_D65[0] + 0.34832189 * ANCHOR_LMS_D65[1]
        scale = (yf / yf_w)[..., None] / 1.0
        cand = np.broadcast_to(36.54 * np.ones(3), src.shape).copy()
        # Rescale neutral to same Yf: neutral Yf per nit is yf_w/36.54.
        cand = cand * (yf / 36.54 / (yf_w / 36.54))[..., None]
        feats, diag = extract_candidate_features(cand, src, _masks(n=12))
        v, a = _val(feats, "chi_med_growth")
        self.assertEqual(a, 1.0)
        self.assertLess(v, 0.0)  # colour loss is finite negative growth
        va, aa = _val(feats, "skin_dtheta_med")
        self.assertEqual((va, aa), (0.0, 0.0))  # hue undefined
        self.assertGreater(diag["n_lost_chroma"], 0)
        # Neutral source -> growth unavailable, tint available.
        ref = _neutral_frame(n=12)
        feats2, _ = extract_candidate_features(cand * 0 + 36.54, ref, _masks(n=12))
        v2, a2 = _val(feats2, "chi_med_growth")
        self.assertEqual((v2, a2), (0.0, 0.0))
        vt, at = _val(feats2, "nearwhite_vec")
        self.assertEqual((vt, at), (0.0, 1.0))


if __name__ == "__main__":
    unittest.main()
