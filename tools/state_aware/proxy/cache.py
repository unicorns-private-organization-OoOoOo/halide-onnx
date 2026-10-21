"""Per-frame training cache. Stored compactly on G: (xd, F reference luminance/PQ in float32; base, ramp in
float16; masks as bool); envelopes, contour spreads and per-pixel planes are rebuilt on the GPU by load()."""
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage as nd

import controller_ref
from joint_rule import amplitude, moments
from metrics import source_masks
from stages import GAMMA, WGT, bilateral_grid, budget_limit, deband, smoothstep
from proxy.formation import amplitude as torch_amplitude, formation as torch_formation, project as torch_project
from proxy.losses import pq_encode_torch

CACHE_DIR = Path("G:/state-aware/m5/cache")


def build_cache(x0, code, name, save=True):
    masks = source_masks(x0, code)
    xd, _ = deband(x0, code, floor=4.0)
    v = np.maximum(xd @ WGT, 0.0) ** (1.0 / GAMMA)
    base_v = bilateral_grid(v, 8, 0.04)
    ramp = smoothstep(code, 2.0 * code, np.abs(nd.gaussian_filter(v - base_v, 0.7)))
    B = budget_limit(x0)
    with torch.no_grad():
        x = torch.from_numpy(np.moveaxis(x0, -1, 0).astype(np.float32)).cuda()
        nits = torch_project(torch_formation(x, torch_amplitude(x, B)), B)
        y_f = (nits * nits.new_tensor(WGT)[:, None, None]).sum(0)
        q_f = 1023.0 * pq_encode_torch(y_f)
    cache = {
        "xd": torch.from_numpy(xd.astype(np.float32)),
        "base_v": torch.from_numpy(base_v.astype(np.float16)),
        "ramp": torch.from_numpy(ramp.astype(np.float16)),
        "y_f": y_f.cpu(), "q_f": q_f.cpu(),
        "texture": torch.from_numpy(masks["texture"]), "flat": torch.from_numpy(masks["flat"]),
        "halo_zone": torch.from_numpy(masks["halo_zone"]),
        "features": torch.from_numpy(controller_ref.features(np.moveaxis(xd, -1, 0), np.moveaxis(x0, -1, 0))),
        "B": float(B), "A0": float(amplitude(*moments(x0), B)),
    }
    if save:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        torch.save(cache, CACHE_DIR / f"{name}.pt")
    return cache


def _spread(q, axis, side=6):
    a = q if axis == 1 else q.T
    left, right = side // 2, side - 1 - side // 2
    padded = F.pad(a[None, None], (left, right, 0, 0), mode="replicate")
    kernel = torch.full((1, 1, 1, side), 1.0 / side, device=q.device)
    mean = F.conv2d(padded, kernel)[0, 0]
    square = F.conv2d(padded * padded, kernel)[0, 0]
    spread = (square - mean * mean).clamp_min(0) * side / (side - 1)
    return spread if axis == 1 else spread.T


def load(cache, device="cuda"):
    """Move to the GPU and rebuild the derived planes the proxy expects."""
    t = {k: (v.to(device).float() if torch.is_tensor(v) and v.is_floating_point() else v.to(device) if torch.is_tensor(v) else v)
         for k, v in cache.items()}
    xd = t["xd"]
    y = (xd * xd.new_tensor(WGT)).sum(-1).clamp_min(0)
    t["y"], t["m"] = y, xd.amax(-1)
    t["d"] = y.pow(1.0 / GAMMA) - t["base_v"]
    t["exclusion"] = torch.ones_like(y)
    q = t["q_f"][None, None]
    t["env_max"] = F.max_pool2d(F.pad(q, (8, 8, 8, 8), mode="replicate"), 17, 1)[0, 0]
    t["env_min"] = -F.max_pool2d(F.pad(-q, (8, 8, 8, 8), mode="replicate"), 17, 1)[0, 0]
    t["ref_spread_h"], t["ref_spread_w"] = _spread(t["q_f"], 0), _spread(t["q_f"], 1)
    return t
