"""Reference stages for the state-aware study: float64 NumPy, no learning.

Frame contract (input):
    16-bit PNG, full-range BT.709 R'G'B' at the 1920-wide working resolution, produced by
    tools/state_aware/extract.py (swscale, tv -> pc). swscale's rgb48 full-range output puts
    peak white at 255 << 8 = 65280 for both 8- and 10-bit sources, so values are divided by
    65280, not 65535. With that, the linearisation matches the converter's source frames
    (fpl_internal_harness preview, 4K, VisionQuest #2 and The Odyssey) to a median luminance
    ratio of 1.0001; residual mean 0.05-0.06 nits from chroma upsampling differences.
    Linearised with the converter's production SDR mode, zero-black BT.1886 (V^2.4), then
    converted to linear BT.2020 and clipped to [0, 1].

Stage contracts:
    deband (D)      luminance only, ray scaling; encoded luminance v = y^(1/2.4);
                    footprint 19x19 range window + gaussian sigma 3 (reflect boundary);
                    gate = 1 - smoothstep(2 code, 4 code, local range).
    detail (E_pre)  luminance only, ray scaling; encoded luminance; bilateral grid
                    8 px / 0.04 range; floor ramp smoothstep(1 code, 2 code, |gauss_0.7(d)|);
                    gain 1.6.
    formation (F)   smooth-chroma v3 float64 reference (maths/experiments/v3_reference),
                    linear BT.2020 relative input, nits output. A is either recomputed from the
                    actual input or supplied. Supplying the original frame's A0 fixes the
                    amplitude, not the frame budget; the budget is checked by the metrics.
    All ray scaling is limited per channel: relative input stays <= 1 in every channel before
    F, and nits stay <= the target peak in every channel after F.
    detail (E_post) luminance only, ray scaling on nits; PQ-encoded luminance; same bilateral
                    structure with the floor measured in 10-bit PQ codes.

"code" is one quantization step of the source: 1/255 for 8-bit, 1/1023 for 10-bit.
"""
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage as nd

MATHS = Path("C:/converter-project/maths")
sys.path.insert(0, str(MATHS))
sys.path.insert(0, str(MATHS / "Research" / "skin_bench"))
sys.path.insert(0, str(MATHS / "experiments" / "v3_reference"))
import v3ref as V  # noqa: E402
from harness.synthetic import M709_TO_2020  # noqa: E402

GAMMA = 2.4
WGT = V.weights()
DETAIL_GAIN = 1.6
BILATERAL_SPACE = 8
BILATERAL_RANGE_ENCODED = 0.04
SWSCALE_FULL_SCALE = 65280.0
PQ_CODE = 1.0 / 1023.0


def smoothstep(e0, e1, t):
    u = np.clip((t - e0) / (e1 - e0), 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def load_frame(path):
    encoded = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if encoded is None or encoded.dtype != np.uint16:
        raise RuntimeError(f"{path}: expected a 16-bit PNG")
    rgb = encoded[:, :, ::-1].astype(np.float64) / SWSCALE_FULL_SCALE
    return np.clip((np.clip(rgb, 0.0, 1.0) ** GAMMA) @ M709_TO_2020.T, 0.0, 1.0)


def code_step(bit_depth):
    """One 8-bit code in encoded luminance, for every source depth. The study's floors were
    tuned in 8-bit units, and 10-bit trailers carry grain far above one 10-bit code: with
    1/1023 the deband gate and the flat masks never fired on any 10-bit validation frame."""
    return 1.0 / 255.0


def luminance(x):
    return x @ WGT


def ray_scale(x, y, y_new, channel_limit):
    ratio = np.where(y > 0, np.maximum(y_new, 0.0) / np.where(y > 0, y, 1.0), 0.0)
    largest = x.max(axis=-1)
    ceiling = np.where(largest > 0, channel_limit / np.where(largest > 0, largest, 1.0), np.inf)
    return x * np.minimum(ratio, np.maximum(ceiling, np.minimum(ratio, 1.0)))[..., None]


def bilateral_grid(image, space, value_range):
    low = image.min()
    gy, gx = np.mgrid[0:image.shape[0], 0:image.shape[1]]
    cells = (np.round(gy / space).astype(int), np.round(gx / space).astype(int),
             np.round((image - low) / value_range).astype(int))
    shape = tuple(c.max() + 2 for c in cells)
    values, weights = np.zeros(shape), np.zeros(shape)
    np.add.at(values, cells, image)
    np.add.at(weights, cells, 1.0)
    values, weights = nd.gaussian_filter(values, 1.0), nd.gaussian_filter(weights, 1.0)
    coords = np.stack([gy / space, gx / space, (image - low) / value_range])
    return nd.map_coordinates(values, coords, order=1) / np.maximum(nd.map_coordinates(weights, coords, order=1), 1e-12)


def deband(x, code, strength=1.0, floor=2.0):
    y = luminance(x)
    v = np.maximum(y, 0.0) ** (1.0 / GAMMA)
    local_range = nd.maximum_filter(v, 19) - nd.minimum_filter(v, 19)
    gate = (1.0 - smoothstep(floor * code, 2.0 * floor * code, local_range)) * strength
    v_new = v + gate * (nd.gaussian_filter(v, 3.0) - v)
    return ray_scale(x, y, np.maximum(v_new, 0.0) ** GAMMA, 1.0), {"deband_gate": gate}


def _impulse_gain(filter_fn):
    impulse = np.zeros((41, 41))
    impulse[20, 20] = 1.0
    return float(np.linalg.norm(filter_fn(impulse)))


GRAIN_RHO = 1.5
HIGHPASS_GAIN = _impulse_gain(lambda i: i - nd.gaussian_filter(i, 1.0))
BASE_GAIN = _impulse_gain(lambda i: nd.gaussian_filter(i, GRAIN_RHO))


def deband_grain(x, code, strength=1.0, k=3.0):
    """Grain-preserving deband: smooth the base b = G_1.5 v and keep the residual v - b.
    Local grain sigma = RMS (over sigma 8) of h = v - G_1 v divided by h's white-noise gain;
    the gate opens where the base's 19x19 range is below tau = sqrt((2c)^2 + (k sigma_b)^2),
    sigma_b being the grain sigma after G_1.5."""
    y = luminance(x)
    v = np.maximum(y, 0.0) ** (1.0 / GAMMA)
    high = v - nd.gaussian_filter(v, 1.0)
    sigma = np.sqrt(nd.gaussian_filter(high * high, 8.0)) / HIGHPASS_GAIN
    base = nd.gaussian_filter(v, GRAIN_RHO)
    tau = np.sqrt((2.0 * code) ** 2 + (k * sigma * BASE_GAIN) ** 2)
    local_range = nd.maximum_filter(base, 19) - nd.minimum_filter(base, 19)
    gate = (1.0 - smoothstep(tau, 2.0 * tau, local_range)) * strength
    v_new = v + gate * (nd.gaussian_filter(base, 3.0) - base)
    return ray_scale(x, y, np.maximum(v_new, 0.0) ** GAMMA, 1.0), {"deband_gate": gate, "grain_sigma": sigma}


def _boost(signal, floor, value_range, gain):
    base = bilateral_grid(signal, BILATERAL_SPACE, value_range)
    detail = signal - base
    ramp = smoothstep(floor, 2.0 * floor, np.abs(nd.gaussian_filter(detail, 0.7)))
    return base + detail * (1.0 + (gain - 1.0) * ramp), ramp


def detail_pre(x, code, gain=DETAIL_GAIN):
    y = luminance(x)
    v = np.maximum(y, 0.0) ** (1.0 / GAMMA)
    v_new, ramp = _boost(v, code, BILATERAL_RANGE_ENCODED, gain)
    return ray_scale(x, y, np.clip(v_new, 0.0, 1.0) ** GAMMA, 1.0), {"detail_ramp": ramp}


def pq_encode(nits):
    m1, m2, c1, c2, c3 = 0.1593017578125, 78.84375, 0.8359375, 18.8515625, 18.6875
    p = np.clip(nits, 0.0, 10000.0) / 10000.0
    pm = p ** m1
    return ((c1 + c2 * pm) / (1.0 + c3 * pm)) ** m2


def pq_decode(code):
    m1, m2, c1, c2, c3 = 0.1593017578125, 78.84375, 0.8359375, 18.8515625, 18.6875
    e = np.clip(code, 0.0, 1.0) ** (1.0 / m2)
    return 10000.0 * (np.maximum(e - c1, 0.0) / (c2 - c3 * e)) ** (1.0 / m1)


def detail_post(nits, gain=DETAIL_GAIN, peak=1000.0):
    y = luminance(nits)
    q = pq_encode(y)
    q_new, ramp = _boost(q, PQ_CODE, BILATERAL_RANGE_ENCODED, gain)
    return ray_scale(nits, y, pq_decode(q_new), peak), {"detail_ramp": ramp}


def formation_amplitude(x):
    return V.formation_A(x)


def formation(x, A=None, path_to_white=False):
    result = V.render(x, A=A, path_to_white=path_to_white)
    return result["out_nits"], {"A": result["A"], "T": result["T"]}


def budget_limit(x0, W=203.0, beta=0.1):
    return (1.0 + beta) * W * float((x0 @ WGT).mean())


def budget_amplitude(x, limit, W=203.0, N=700.0):
    """A that keeps the unclipped mean of W*y + A*y^5 at the original-frame limit B."""
    y = np.maximum(x @ WGT, 0.0)
    m1, m5 = float(y.mean()), float((y ** 5).mean())
    if m5 <= 0.0:
        return 0.0
    return float(np.clip((limit - W * m1) / m5, 0.0, N - W))


def budget_project(nits, limit, peak=1000.0, uniform=False, iterations=60):
    """Y* = clip(Y - lambda w, 0, L) with L the ray's channel ceiling and lambda >= 0 the
    smallest value with mean(Y*) <= limit (monotone, so bisection is exact).
    w = Y (default) is a pure exposure scale; w = 1 (uniform) subtracts equal nits everywhere,
    which crushes shadows and inflates PQ-domain contrast."""
    y = nits @ WGT
    largest = nits.max(axis=-1)
    ceiling = np.where(largest > 0, peak * y / np.where(largest > 0, largest, 1.0), 0.0)
    target = np.minimum(y, ceiling)
    if target.mean() <= limit:
        scale = np.where(y > 0, target / np.where(y > 0, y, 1.0), 0.0)
        return nits * scale[..., None], 0.0
    if not uniform:
        factor = limit / target.mean()
        scale = np.where(y > 0, target * factor / np.where(y > 0, y, 1.0), 0.0)
        return nits * scale[..., None], 1.0 - factor
    low, high = 0.0, float(target.max())
    for _ in range(iterations):
        mid = 0.5 * (low + high)
        if np.clip(target - mid, 0.0, ceiling).mean() > limit:
            low = mid
        else:
            high = mid
    y_new = np.clip(target - high, 0.0, ceiling)
    scale = np.where(y > 0, y_new / np.where(y > 0, y, 1.0), 0.0)
    return nits * scale[..., None], high
