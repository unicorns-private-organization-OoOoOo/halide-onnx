"""Torch port of v3ref.render (defaults) + formation amplitude/projection."""
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

MATHS = Path("C:/converter-project/maths")
for _p in (str(MATHS), str(MATHS / "experiments" / "v3_reference")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import v3ref as V  # noqa: E402

W_DEF, N_DEF, P_DEF, BETA_DEF = 203.0, 700.0, 1000.0, 0.1
R_LOOK, R0, SPAN = 1.25, 1.25, 0.25

_LUT = {}


def _lut(device, dtype):
    key = (str(device), str(dtype))
    if key not in _LUT:
        tab = V.load_lut(np_float := __import__("numpy").float64)
        _LUT[key] = {k: torch.as_tensor(tab[k], dtype=dtype, device=device)
                     for k in ("p1", "p2", "th", "th1", "kap")}
    return _LUT[key]


def _W(device, dtype):
    return torch.tensor([0.2627002120112671, 0.6779980715188708, 0.0593017164698620],
                        dtype=dtype, device=device)


def _basis(device, dtype):
    w = _W(device, dtype)
    b1 = torch.stack([w[1], -w[0], torch.zeros((), dtype=dtype, device=device)])
    b1 = b1 / torch.sqrt(w[0] * w[1] * (w[0] + w[1]))
    vol = torch.sqrt(w[0] * w[1] * w[2])
    cr = torch.stack([b1[2] - b1[1], b1[0] - b1[2], b1[1] - b1[0]])
    b2 = vol * cr / w
    return b1, b2


def _qturn(z, device, dtype):
    w = _W(device, dtype)
    vol = torch.sqrt(w[0] * w[1] * w[2])
    cr = torch.stack([z[..., 2] - z[..., 1], z[..., 0] - z[..., 2], z[..., 1] - z[..., 0]], dim=-1)
    return vol * cr / w


def _rot(th, z, device, dtype):
    jz = _qturn(z, device, dtype)
    c, s = torch.cos(th), torch.sin(th)
    return c[..., None] * z + s[..., None] * jz


def _box3(a):
    return F.avg_pool2d(F.pad(a.unsqueeze(0).unsqueeze(0), (1, 1, 1, 1), mode="replicate"), 3, 1).squeeze(0).squeeze(0)


def _ss(e0, e1, v):
    t = torch.clamp((v - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _ss_prim(a, b, s):
    t = torch.clamp((s - a) / (b - a), 0.0, 1.0)
    return (b - a) * (t ** 3 - t ** 4 * 0.5) + torch.clamp(s - b, min=0.0)


def _net_closed(s):
    idip = _ss_prim(0.12, 0.22, s) - _ss_prim(0.38, 0.44, s)
    irec = _ss_prim(0.42, 0.46, s) - _ss_prim(0.52, 0.60, s)
    dip_t = (10.0 / 2 + 16.0 + 6.0 / 2) / 100.0
    rec_t = (4.0 / 2 + 6.0 + 8.0 / 2) / 100.0
    return idip - (dip_t / rec_t) * irec


def _bilin(M, a, b):
    m, n = M.shape[0] - 1, M.shape[1] - 1
    ha = 0.73 / 15.0
    ua = torch.clamp((a - 0.02) / ha, 0.0, float(m))
    ub = torch.clamp((b + 0.15) / 0.05, 0.0, float(n))
    i = torch.clamp(ua.floor().long(), 0, m - 1)
    j = torch.clamp(ub.floor().long(), 0, n - 1)
    ta = ua - i.to(ua.dtype)
    tb = ub - j.to(ub.dtype)
    w00 = (1 - ta) * (1 - tb)
    w10 = ta * (1 - tb)
    w01 = (1 - ta) * tb
    w11 = ta * tb
    return w00 * M[i, j] + w10 * M[i + 1, j] + w01 * M[i, j + 1] + w11 * M[i + 1, j + 1]


def _cos_skin(p1, p2, dtype, device):
    u0, u1 = 0.9199004885904384, 0.3921518724819161
    num = p1 * u0 + p2 * u1
    den = torch.sqrt(p1 * p1 + p2 * p2 + 1e-16)
    return num / den


def _allocate(T, ray, r, P):
    zero, one = 0.0, 1.0
    u = T / P
    j = (P - T) / P
    neg = torch.clamp(-ray, min=0.0)
    pos = torch.clamp(ray, min=0.0)
    a = r[..., None] * (j[..., None] * neg + u[..., None] * pos)
    amax = a.amax(dim=-1)
    m = torch.clamp(torch.maximum(j, amax), min=1e-30)
    m = torch.where(m > zero, m, torch.ones_like(m))
    jm = j / m
    am = a / m[..., None]
    s = jm ** 8 + (am ** 8).sum(dim=-1)
    den = torch.sqrt(torch.sqrt(torch.sqrt(torch.clamp(s, min=1e-60))))
    safe = torch.where(den > zero, den, torch.ones_like(den))
    c = r * jm / safe
    out = T[..., None] * (one + c[..., None] * ray)
    out = torch.clamp(out, 0.0, P)
    white = T >= P
    c = torch.where(white, torch.zeros_like(c), c)
    wout = torch.broadcast_to(T[..., None], ray.shape)
    out = torch.where(white[..., None], wout, out)
    return c, out


def formation(x, A, W=W_DEF, P=P_DEF):
    """Differentiable v3ref.render(x, A=A) nits. x: (3,H,W) float32 CUDA, A: scalar tensor/float."""
    device, dtype = x.device, x.dtype
    xc = x.permute(1, 2, 0).contiguous()
    w = _W(device, dtype)
    y = xc @ w
    ys = torch.where(y > 0, y, torch.ones_like(y))
    z = torch.where((y > 0)[..., None], xc / ys[..., None] - 1.0, torch.zeros_like(xc))
    b1, b2 = _basis(device, dtype)
    p1 = (w * z * b1).sum(-1)
    p2 = (w * z * b2).sum(-1)
    g1, g2 = _box3(p1), _box3(p2)
    s = torch.sqrt(g1 * g1 + g2 * g2 + 1e-16)
    cos_t = _cos_skin(g1, g2, dtype, device)
    sector = _ss(0.996, 0.999, cos_t)
    luma = 1.0 - _ss(0.09, 0.12, y)
    skin_gate = sector * luma
    gate = skin_gate
    net = _net_closed(torch.clamp(s, 0.0, 2.5))
    deficit = 0.25 * gate * torch.clamp(net, min=0.0)
    safe = torch.clamp(s, min=1e-4)
    r = torch.clamp(R0 - deficit / safe, 1.0, R0)
    r_dip = torch.where(s > 1e-4, r, torch.full_like(r, R0))
    r_px = torch.clamp(R_LOOK - (R0 - r_dip) * (R_LOOK - 1.0) / SPAN, 1.0, R_LOOK)
    tab = _lut(device, dtype)
    th = _bilin(tab["th"], p1, p2)
    th1 = _bilin(tab["th1"], p1, p2)
    kap = _bilin(tab["kap"], p1, p2)
    cos_w = _cos_skin(p1, p2, dtype, device)
    wide = _ss(0.75, 0.92, cos_w)
    skin = torch.clamp(skin_gate, 0.0, 1.0)
    h = torch.clamp((r_px - 1.0) / 0.25, 0.0, 1.2)
    theta = (skin * th1 + (1.0 - skin) * th) * wide * h
    kappa = 1.0 + (kap - 1.0) * (1.0 - skin) * wide * torch.clamp(h, max=1.0)
    rot = _rot(theta, z, device, dtype)
    z_held = rot * kappa[..., None]
    Aval = A if torch.is_tensor(A) else torch.tensor(A, dtype=dtype, device=device)
    y4 = (y * y) ** 2
    T = torch.clamp(y * (W + Aval * y4), max=P)
    rb = r_px
    _, out = _allocate(T, z_held, rb, P)
    out = torch.where((y > 0)[..., None], out, torch.zeros_like(out))
    return out.permute(2, 0, 1).contiguous()


def amplitude(x, B, W=W_DEF, N=N_DEF):
    """clip((B - 203*mean y)/mean y^5, 0, N-W). x: (3,H,W)."""
    device, dtype = x.device, x.dtype
    w = _W(device, dtype)
    y = torch.clamp(x.permute(1, 2, 0) @ w, min=0.0)
    m1 = y.mean()
    m5 = (y ** 5).mean()
    B = B if torch.is_tensor(B) else torch.tensor(B, dtype=dtype, device=device)
    raw = (B - W * m1) / torch.clamp(m5, min=1e-30)
    raw = torch.where(m5 > 0, raw, torch.zeros_like(raw))
    return torch.clamp(raw, 0.0, N - W)


def project(nits, B, peak=P_DEF):
    """Proportional common-budget projection with per-ray ceilings (stages.budget_project uniform=False)."""
    w = _W(nits.device, nits.dtype)
    y = (nits.permute(1, 2, 0) @ w)
    largest = nits.amax(dim=0)
    safe_l = torch.where(largest > 0, largest, torch.ones_like(largest))
    ceiling = torch.where(largest > 0, peak * y / safe_l, torch.zeros_like(y))
    target = torch.minimum(y, ceiling)
    B = B if torch.is_tensor(B) else torch.tensor(B, dtype=nits.dtype, device=nits.device)
    mean_t = target.mean()
    factor = torch.where(mean_t > 0, torch.clamp(B / torch.clamp(mean_t, min=1e-30), max=1.0), torch.ones_like(mean_t))
    factor = torch.where(mean_t <= B, torch.ones_like(factor), factor)
    safe_y = torch.where(y > 0, y, torch.ones_like(y))
    scale = torch.where(y > 0, target * factor / safe_y, torch.zeros_like(y))
    return (nits * scale.unsqueeze(0))
