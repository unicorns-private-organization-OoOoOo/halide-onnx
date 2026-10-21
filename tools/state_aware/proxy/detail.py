"""Torch JD4 E on cached D@4 state. Images are (H, W, 3) linear relative, planes (H, W)."""
import torch

WGT = (0.2627002120112671, 0.6779980715188708, 0.0593017164698620)
GAMMA = 2.4


def ray_scale(x, y, y_new, channel_limit):
    ratio = torch.where(y > 0, y_new.clamp_min(0) / torch.where(y > 0, y, torch.ones_like(y)), torch.zeros_like(y))
    largest = x.amax(-1)
    ceiling = torch.where(largest > 0, channel_limit / torch.where(largest > 0, largest, torch.ones_like(largest)),
                          torch.full_like(largest, 1e30))
    return x * torch.minimum(ratio, torch.maximum(ceiling, torch.minimum(ratio, torch.ones_like(ratio))))[..., None]


def apply_gain(xd, base_v, ramp, excess):
    """v' = v + ramp (g - 1) d with excess = g - 1, then stages.detail_pre's clip and ray scaling."""
    y = (xd * xd.new_tensor(WGT)).sum(-1)
    v = y.clamp_min(0).pow(1.0 / GAMMA)
    v_new = v + ramp * excess * (v - base_v)
    return ray_scale(xd, y, v_new.clamp(0, 1).pow(GAMMA), 1.0)


def _pq_slope(nits):
    m, n, c1, c2, c3 = 0.1593017578125, 78.84375, 0.8359375, 18.8515625, 18.6875
    L = nits.clamp(1e-6, 9999.0)
    p = (L / 10000.0).pow(m)
    return 1023.0 * ((c1 + c2 * p) / (1.0 + c3 * p)).pow(n) * n * m * (c2 - c1 * c3) * p / (L * (c1 + c2 * p) * (1.0 + c3 * p))


def _ratio(y, A, k):
    gamma_term = GAMMA * y.clamp_min(1e-12).pow(1.0 - 1.0 / GAMMA)
    jk = _pq_slope(k * (203.0 * y + A * y.pow(5))) * k * (203.0 + 5.0 * A * y.pow(4)) * gamma_term
    jw = _pq_slope(203.0 * y) * 203.0 * gamma_term
    return jk / jw.clamp_min(1e-30)


def _smoothstep(e0, e1, t):
    u = ((t - e0) / (e1 - e0)).clamp(0, 1)
    return u * u * (3 - 2 * u)


def jd4_excess(cache, g_star, A, k, g_max=3.5):
    """joint_rule.Joint._apply split into the uncapped excess (g0-1)*exclusion*headroom*k^2 and the ray cap."""
    y, m, d, r = cache["y"], cache["m"], cache["d"], cache["ramp"]
    g0 = torch.minimum((g_star / _ratio(y, A, 1.0)).clamp(1.0, g_max), (g_star / _ratio(y, A, k)).clamp(1.0, g_max))
    peak = torch.where(y > 1e-6, (203.0 * y + A * y.pow(5)) * m / y.clamp_min(1e-12), torch.full_like(y, 1000.0))
    headroom = torch.where(y > 1e-6, _smoothstep(50.0, 200.0, 1000.0 - peak), torch.zeros_like(y))
    excess = (g0 - 1.0) * cache["exclusion"] * headroom * k * k
    ceiling_v = torch.where(m > 0, (y.clamp_min(0) / m.clamp_min(1e-12)).pow(1.0 / GAMMA), torch.zeros_like(y))
    v = y.clamp_min(0).pow(1.0 / GAMMA)
    swing = r * d.abs()
    cap = torch.where(swing > 0, 0.8 * (ceiling_v - v).clamp_min(0) / swing.clamp_min(1e-30), torch.full_like(y, g_max - 1.0))
    valid = (y > 1e-6).to(y.dtype)
    return excess * valid, cap
