"""Synthetic deband check: banded SDR ramp plus grain. Reports grain retention (high-pass std of
output / input) and fixed-reference step severity S1 (8-bit codes) for Gaussian D and grain D."""
import numpy as np
from scipy import ndimage as nd

import metrics as M
import stages as S

H, W = 256, 768
code = 1.0 / 255.0
clean = np.tile(np.linspace(0.30, 0.40, W), (H, 1))
banded = np.floor(clean / (3 * code)) * 3 * code
mask = np.ones((H, W), bool)


def to_x(v):
    return np.repeat((np.clip(v, 0, 1) ** 2.4)[..., None], 3, axis=2) / S.WGT.sum()


def to_v(x):
    return np.maximum(x @ S.WGT, 0.0) ** (1 / 2.4)


def highpass(v):
    return (v - nd.gaussian_filter(v, 1.0))[16:-16, 16:-16].std()


print(f"{'grain':>18s} {'variant':>10s} {'retention':>10s} {'S1 steps':>9s} {'S1 input':>9s}")
for sigma_codes, correlated in ((0.0, False), (0.6, False), (1.5, False), (1.5, True), (3.0, True)):
    rng = np.random.default_rng(1)
    n = rng.standard_normal((H, W))
    if correlated:
        n = nd.gaussian_filter(n, 1.0)
        n /= n.std()
    v_in = banded + sigma_codes * code * n
    x = to_x(v_in)
    reference = v_in / code
    s1_in = M.coherent_steps(reference, mask, reference=reference)[1]
    for name, fn in (("gaussian", S.deband), ("grain", S.deband_grain)):
        v_out = to_v(fn(x, code)[0])
        retention = highpass(v_out) / highpass(v_in) if sigma_codes else float("nan")
        s1 = M.coherent_steps(v_out / code, mask, reference=reference)[1]
        label = f"{sigma_codes} {'corr' if correlated else 'white'}"
        print(f"{label:>18s} {name:>10s} {retention:10.3f} {s1:9.2f} {s1_in:9.2f}")
