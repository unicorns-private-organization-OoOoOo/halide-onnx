"""Per-frame cache builder: numpy/scipy reference, torch tensors out."""
import sys
from pathlib import Path
import numpy as np
import torch
from scipy import ndimage as nd

from stages import WGT, GAMMA, pq_encode, deband, bilateral_grid, smoothstep, budget_limit, budget_amplitude, budget_project
from stages import formation as ref_formation
from joint_rule import amplitude, moments
from metrics import source_masks
import controller_ref

CACHE_DIR = Path("G:/state-aware/m5/cache")
W = 203.0


def _band(q, sigma):
    return nd.gaussian_filter(q, sigma * 0.5) - nd.gaussian_filter(q, sigma)


def _contour_spread(q, side=6):
    kernel = np.ones(side) / side
    outs = []
    for axis in (0, 1):
        a = np.moveaxis(q, axis, 1)
        mean = nd.convolve1d(a, kernel, axis=1, mode="nearest")
        sq = nd.convolve1d(a * a, kernel, axis=1, mode="nearest")
        outs.append(np.moveaxis(np.maximum(sq - mean * mean, 0.0) * side / (side - 1), 1, axis))
    return outs


def build_cache(x0, code, name):
    """x0: (H,W,3) float64 linear; code: bit depth. Saves <name>.pt, returns dict."""
    masks = source_masks(x0, code)
    xd, _ = deband(x0, code, floor=4.0)
    y = np.maximum(xd @ WGT, 0.0)
    v = np.maximum(y, 0.0) ** (1.0 / GAMMA)
    base_v = bilateral_grid(v, 8, 0.04)
    d = v - base_v
    ramp = smoothstep(code, 2.0 * code, np.abs(nd.gaussian_filter(d, 0.7)))
    m = xd.max(axis=-1)
    B = budget_limit(x0)
    A0 = amplitude(*moments(x0), B)
    F_nits = budget_project(ref_formation(x0, A=budget_amplitude(x0, B))[0], B)[0]
    q_f = 1023.0 * pq_encode(F_nits @ WGT)
    env_max = nd.maximum_filter(q_f, 17)
    env_min = nd.minimum_filter(q_f, 17)
    ref_spreads = _contour_spread(q_f)
    cur = np.moveaxis(xd.astype(np.float32), -1, 0)
    src = np.moveaxis(x0.astype(np.float32), -1, 0)
    feats = controller_ref.features(cur, src)
    cache = {
        "x0": torch.from_numpy(x0.astype(np.float32)),
        "xd": torch.from_numpy(xd.astype(np.float32)),
        "base_v": torch.from_numpy(base_v.astype(np.float32)),
        "ramp": torch.from_numpy(ramp.astype(np.float32)),
        "exclusion": torch.ones(x0.shape[:2], dtype=torch.float32),
        "y": torch.from_numpy(y.astype(np.float32)),
        "d": torch.from_numpy(d.astype(np.float32)),
        "m": torch.from_numpy(m.astype(np.float32)),
        "F_nits": torch.from_numpy(F_nits.astype(np.float32)),
        "q_f": torch.from_numpy(q_f.astype(np.float32)),
        "env_max": torch.from_numpy(env_max.astype(np.float32)),
        "env_min": torch.from_numpy(env_min.astype(np.float32)),
        "ref_spread_h": torch.from_numpy(ref_spreads[0].astype(np.float32)),
        "ref_spread_w": torch.from_numpy(ref_spreads[1].astype(np.float32)),
        "texture": torch.from_numpy(masks["texture"]),
        "flat": torch.from_numpy(masks["flat"]),
        "halo_zone": torch.from_numpy(masks["halo_zone"]),
        "features": torch.from_numpy(feats),
        "B": float(B),
        "A0": float(A0),
    }
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(cache, CACHE_DIR / f"{name}.pt")
    return cache
