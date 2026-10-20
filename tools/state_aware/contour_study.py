"""Factorial check of the contour detector: fixed underlying steps, varying noise.

If the self-normalised count rises only because noise falls while the steps stay fixed, the
detector is confounded by denoising. The fixed-reference variant uses the noisy baseline's
spread for every output, so it should depend on the steps alone."""
import numpy as np
from scipy import ndimage as nd

import metrics as M

H, W, SEEDS = 256, 512, 3
ramp = np.tile(np.linspace(300.0, 340.0, W), (H, 1))
fields = {"smooth": ramp, "banded": np.floor(ramp / 4.0) * 4.0}
mask = np.ones((H, W), bool)


def noise(rng, sigma, correlated):
    n = rng.standard_normal((H, W))
    if correlated:
        n = nd.gaussian_filter(n, 1.0)
        n /= n.std()
    return sigma * n


def row(label, values):
    print(f"{label:34s}" + "".join(f"{v:9.2f}" for v in values))


for correlated in (False, True):
    print(f"\n{'correlated' if correlated else 'white'} noise; columns are sigma (PQ codes) 0, 0.5, 1, 1.5, 2, 3")
    sigmas = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0)
    for name, field in fields.items():
        self_density, ref_density, ref_s1 = [], [], []
        for sigma in sigmas:
            d, r, s = [], [], []
            for seed in range(SEEDS):
                rng = np.random.default_rng(seed)
                baseline = field + noise(rng, 2.0, correlated)
                out = field + noise(rng, sigma, correlated)
                d.append(M.coherent_steps(out, mask)[0])
                ref = M.coherent_steps(out, mask, reference=baseline)
                r.append(ref[0])
                s.append(ref[1])
            self_density.append(np.mean(d))
            ref_density.append(np.mean(r))
            ref_s1.append(np.mean(s))
        row(f"{name}: self density", self_density)
        row(f"{name}: fixed-ref density", ref_density)
        row(f"{name}: fixed-ref S1", ref_s1)

print("\nGaussian D (sigma 3) on the noisy baseline, sigma 2 white noise")
for name, field in fields.items():
    rng = np.random.default_rng(0)
    baseline = field + noise(rng, 2.0, False)
    smoothed = nd.gaussian_filter(baseline, 3.0)
    for label, image in (("baseline", baseline), ("D output", smoothed)):
        density, s1, s2, jump = M.coherent_steps(image, mask, reference=baseline)
        print(f"{name:7s} {label:9s} self {M.coherent_steps(image, mask)[0]:7.2f}  fixed-ref {density:7.2f}  S1 {s1:7.2f}  S2 {s2:7.2f}")
