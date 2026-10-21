"""Differentiable JD4 (optionally with a learned multiplier on its gain excess) -> F -> projection, from a cache."""
import torch

from proxy.detail import WGT, apply_gain, jd4_excess
from proxy.formation import amplitude, formation, project
from proxy.losses import pq_encode_torch


def to_device(cache, device="cuda"):
    return {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in cache.items()}


def luminance(x_hwc):
    return (x_hwc * x_hwc.new_tensor(WGT)).sum(-1)


def moments(x_hwc):
    y = luminance(x_hwc).clamp_min(0)
    return y.mean(), y.pow(5).mean()


def render(cache, g_star, multiplier=None, g_max=3.5, cap_total=2.5):
    """multiplier: (H, W) residual m on JD4's gain excess, or None for JD4 itself."""
    B = cache["B"]
    excess0, cap0 = jd4_excess(cache, g_star, cache["A0"], 1.0, g_max)
    provisional = apply_gain(cache["xd"], cache["base_v"], cache["ramp"], torch.minimum(excess0, cap0))
    with torch.no_grad():
        m1, m5 = moments(provisional)
        A_hat = torch.clamp((B - 203.0 * m1) / m5, 0.0, 497.0) if m5 > 0 else torch.zeros((), device=m1.device)
        total = 203.0 * m1 + A_hat * m5
        k_hat = float(min(1.0, B / float(total))) if total > 0 else 1.0
    excess, cap = jd4_excess(cache, g_star, float(A_hat), k_hat, g_max)
    if multiplier is not None:
        excess = multiplier * excess
    gain = torch.minimum(torch.minimum(excess, cap), torch.full_like(excess, cap_total))
    xe = apply_gain(cache["xd"], cache["base_v"], cache["ramp"], gain)
    xe_chw = xe.permute(2, 0, 1)
    nits = project(formation(xe_chw, amplitude(xe_chw, B)), B).permute(1, 2, 0)
    y = luminance(nits)
    return {"nits": nits, "y": y, "q": 1023.0 * pq_encode_torch(y), "gain": gain}
