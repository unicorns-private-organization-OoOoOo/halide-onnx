"""Hand-derived joint D/E rule (astra spec, AstraJointRule): the baseline a learned controller must beat.

D strength = existing gate x band confidence. E is excluded within 9 px of any D activity, and its
gain targets a PQ detail amplification g* relative to the SDR-white mapping Q(W y), using the exact
local Jacobian of PQ(k (W y + A y^5)) with respect to encoded luminance. It is reduced near the
per-channel peak and capped by the pre-F ray ceiling. A and the projection factor k are predicted
once from a provisional E pass."""
import numpy as np
from scipy import ndimage as nd

import stages as S

W, N, P, BETA = 203.0, 700.0, 1000.0, 0.1
M_PQ, N_PQ = 0.1593017578125, 78.84375
C1, C2, C3 = 0.8359375, 18.8515625, 18.6875


def pq_codes(nits):
    return 1023.0 * S.pq_encode(nits)


def pq_slope(nits):
    L = np.clip(nits, 1e-6, 9999.0)
    p = (L / 10000.0) ** M_PQ
    return pq_codes(L) * N_PQ * M_PQ * (C2 - C1 * C3) * p / (L * (C1 + C2 * p) * (1.0 + C3 * p))


def shift(a, offset, axis):
    index = np.clip(np.arange(a.shape[axis]) + offset, 0, a.shape[axis] - 1)
    return np.take(a, index, axis=axis)


def band_confidence(u, code):
    confidence = np.zeros_like(u)
    kernel = np.ones(6) / 6.0
    for axis in (0, 1):
        mean = nd.convolve1d(u, kernel, axis=axis, mode="nearest")
        square = nd.convolve1d(u * u, kernel, axis=axis, mode="nearest")
        variance = np.maximum(square - mean * mean, 0.0) * 6.0 / 5.0
        mean_left, mean_right = shift(mean, -3, axis), shift(mean, 3, axis)
        var_left, var_right = shift(variance, -3, axis), shift(variance, 3, axis)
        jump = np.abs(mean_right - mean_left)
        rho = np.sqrt(var_left + var_right) / np.maximum(jump, 1e-6)
        edge = S.smoothstep(0.5 * code, 1.5 * code, jump) * (1.0 - S.smoothstep(0.15, 0.35, rho))
        confidence = np.maximum(confidence, edge)
    return nd.maximum_filter(confidence, 7)


def deband(x0, code, variant):
    y = S.luminance(x0)
    v = np.maximum(y, 0.0) ** (1.0 / S.GAMMA)
    if variant == "grain":
        high = v - nd.gaussian_filter(v, 1.0)
        sigma = np.sqrt(nd.gaussian_filter(high * high, 8.0)) / S.HIGHPASS_GAIN
        u = nd.gaussian_filter(v, S.GRAIN_RHO)
        tau = np.sqrt((2.0 * code) ** 2 + (3.0 * sigma * S.BASE_GAIN) ** 2)
        gate = 1.0 - S.smoothstep(tau, 2.0 * tau, nd.maximum_filter(u, 19) - nd.minimum_filter(u, 19))
    else:
        u = v
        gate = 1.0 - S.smoothstep(2.0 * code, 4.0 * code, nd.maximum_filter(v, 19) - nd.minimum_filter(v, 19))
    alpha = gate * band_confidence(u, code)
    v_new = v + alpha * (nd.gaussian_filter(u, 3.0) - u)
    return S.ray_scale(x0, y, np.maximum(v_new, 0.0) ** S.GAMMA, 1.0), alpha


def ratio(y, A, k):
    gamma_term = S.GAMMA * np.maximum(y, 1e-12) ** (1.0 - 1.0 / S.GAMMA)
    jk = pq_slope(k * (W * y + A * y ** 5)) * k * (W + 5.0 * A * y ** 4) * gamma_term
    jw = pq_slope(W * y) * W * gamma_term
    return jk / np.maximum(jw, 1e-30)


def moments(x):
    y = np.maximum(S.luminance(x), 0.0)
    return float(y.mean()), float((y ** 5).mean())


def amplitude(m1, m5, B):
    return 0.0 if m5 <= 0.0 else float(np.clip((B - W * m1) / m5, 0.0, N - W))


class Joint:
    def __init__(self, x0, code, deband_variant=None):
        self.x0, self.code = x0, code
        self.B = S.budget_limit(x0)
        if deband_variant and deband_variant.startswith("floor"):
            self.xd = S.deband(x0, code, floor=float(deband_variant[5:]))[0]
            self.exclusion = np.ones(x0.shape[:2])
        elif deband_variant:
            self.xd, alpha = deband(x0, code, deband_variant)
            self.exclusion = 1.0 - nd.maximum_filter((alpha > 1e-6).astype(float), 19)
        else:
            self.xd, self.exclusion = x0, np.ones(x0.shape[:2])
        self.y = S.luminance(self.xd)
        self.v = np.maximum(self.y, 0.0) ** (1.0 / S.GAMMA)
        base = S.bilateral_grid(self.v, S.BILATERAL_SPACE, S.BILATERAL_RANGE_ENCODED)
        self.d = self.v - base
        self.r = S.smoothstep(code, 2.0 * code, np.abs(nd.gaussian_filter(self.d, 0.7)))
        self.m = self.xd.max(axis=-1)
        self.A0 = amplitude(*moments(x0), self.B)

    def _apply(self, g_star, A, k, g_max):
        y = self.y
        g0 = np.minimum(np.clip(g_star / ratio(y, A, 1.0), 1.0, g_max), np.clip(g_star / ratio(y, A, k), 1.0, g_max))
        peak = np.where(y > 1e-6, (W * y + A * y ** 5) * self.m / np.maximum(y, 1e-12), P)
        headroom = np.where(y > 1e-6, S.smoothstep(50.0, 200.0, P - peak), 0.0)
        excess = (g0 - 1.0) * self.exclusion * headroom * k * k
        ceiling_v = np.where(self.m > 0, (np.maximum(y, 0.0) / np.maximum(self.m, 1e-12)) ** (1.0 / S.GAMMA), 0.0)
        swing = self.r * np.abs(self.d)
        cap = np.where(swing > 0, 0.8 * np.maximum(ceiling_v - self.v, 0.0) / np.maximum(swing, 1e-30), g_max - 1.0)
        gain = np.where(y > 1e-6, 1.0 + np.minimum(excess, cap), 1.0)
        v_new = self.v + self.r * (gain - 1.0) * self.d
        return S.ray_scale(self.xd, y, np.clip(v_new, 0.0, 1.0) ** S.GAMMA, 1.0), gain

    def run(self, g_star, g_max=2.0):
        provisional, _ = self._apply(g_star, self.A0, 1.0, g_max)
        m1, m5 = moments(provisional)
        A_hat = amplitude(m1, m5, self.B)
        total = W * m1 + A_hat * m5
        k_hat = 1.0 if total <= 0.0 else min(1.0, self.B / total)
        out, gain = self._apply(g_star, A_hat, k_hat, g_max)
        return out, {"A_hat": A_hat, "k_hat": k_hat, "gain_mean": float(gain.mean()),
                     "gain_saturated": float((gain >= g_max - 1e-9).mean())}
