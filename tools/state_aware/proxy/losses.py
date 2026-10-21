"""Torch metric surrogates: detail d/o, halo CVaR, drift, smooth contour S1."""
import torch
import torch.nn.functional as F


def _gauss_kernel(sigma, device, dtype):
    r = int(4 * sigma + 0.5)
    x = torch.arange(-r, r + 1, device=device, dtype=dtype)
    k = torch.exp(-0.5 * (x / sigma) ** 2)
    return k / k.sum()


def _symmetric(a, p, dim):
    """scipy mode='reflect' (half-sample symmetric: d c b a | a b c d), repeated for pads beyond the extent."""
    n = a.shape[dim]
    index = torch.arange(-p, n + p, device=a.device)
    period = 2 * n
    j = torch.remainder(index, period)
    j = torch.where(j < n, j, period - 1 - j)
    return a.index_select(dim, j)


def _sep_filter(q, sigma):
    k = _gauss_kernel(sigma, q.device, q.dtype)
    p = k.numel() // 2
    q = _symmetric(_symmetric(q, p, 0), p, 1)[None, None]
    q = F.conv2d(q, k.view(1, 1, 1, -1))
    q = F.conv2d(q, k.view(1, 1, -1, 1))
    return q[0, 0]


def band(q, sigma):
    return _sep_filter(q, sigma * 0.5) - _sep_filter(q, sigma)


def detail_do(q_out, q_base, mask):
    """Torch metrics.detail_gain at sigma 2. Mirrors metrics.py:55-74."""
    bo = band(q_out, 2.0)[mask]
    bb = band(q_base, 2.0)[mask]
    energy = (bb * bb).sum()
    if bo.numel() < 256 or energy <= 1e-9 * bo.numel():
        nan = torch.tensor(float("nan"), device=q_out.device, dtype=q_out.dtype)
        return nan, nan
    d = (bo * bb).sum() / energy
    o = (((bo - d * bb) ** 2).sum()) / energy
    return d, o


def halo_cvar(q_out, q_env_max, q_env_min, halo_zone, frac=0.01):
    """Mean of worst 1% envelope excursions over halo zone. Mirrors metrics.py:124-133."""
    exc = torch.maximum(torch.maximum(q_out - q_env_max, q_env_min - q_out),
                        torch.zeros_like(q_out))[halo_zone]
    if exc.numel() == 0:
        return torch.tensor(float("nan"), device=q_out.device, dtype=q_out.dtype)
    k = max(1, int(exc.numel() * frac))
    return torch.topk(exc, k, sorted=False).values.mean()


def drift(y_out, y_f):
    """Mean abs sigma-16 low-pass luminance difference. Mirrors metrics.py:193."""
    return (_sep_filter(y_out, 16.0) - _sep_filter(y_f, 16.0)).abs().mean()


def contour_s1_smooth(q, spread_h, spread_w, mask, side=6, jump=1.0, t=5.0, sharp=8.0):
    """Fixed-reference contour S1 (metrics.coherent_steps with reference) with sigmoid transitions at
    |jump| = 1 code and t = 5; spreads are the cached per-run variances of the F reference."""
    kernel = torch.full((side,), 1.0 / side, device=q.device, dtype=q.dtype)
    m = mask.to(q.dtype)
    total, tested = q.new_zeros(()), 0.0
    for a, r, mm in ((q.T, spread_h.T, m.T), (q, spread_w, m)):
        mean = _conv1(a, kernel)
        jmp = mean[:, side:] - mean[:, :-side]
        tt = jmp.abs() / torch.sqrt((r[:, :-side] + r[:, side:]) / side + 0.25 ** 2 + 1e-12)
        window = _conv1(mm, torch.ones(2 * side, device=q.device, dtype=q.dtype), pad_mode="constant")
        valid = (window >= 2 * side - 1e-6)[:, side // 2:side // 2 + jmp.shape[1]].to(q.dtype)
        w = torch.sigmoid(sharp * (jmp.abs() - jump)) * torch.sigmoid(sharp * (tt - t))
        total = total + (jmp.abs() * w * valid).sum()
        tested += float(valid.sum())
    return 1000.0 * total / max(tested, 1.0)


def _conv1(a, kernel, pad_mode="replicate"):
    n = kernel.numel()
    left, right = n // 2, n - 1 - n // 2
    a4 = F.pad(a[None, None], (left, right, 0, 0), mode=pad_mode)
    return F.conv2d(a4, kernel.view(1, 1, 1, -1))[0, 0]


def pq_encode_torch(nits):
    m1, m2, c1, c2, c3 = 0.1593017578125, 78.84375, 0.8359375, 18.8515625, 18.6875
    n = nits.clamp(0, 10000) / 10000.0
    pm = n.pow(m1)
    return ((c1 + c2 * pm) / (1.0 + c3 * pm)).pow(m2)
