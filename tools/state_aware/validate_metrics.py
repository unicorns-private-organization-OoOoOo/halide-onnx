"""Synthetic checks: each metric must report the effect that was planted, and nothing else."""
import numpy as np
from scipy import ndimage as nd

import metrics as M
from stages import WGT, pq_decode

rng = np.random.default_rng(3)
H, W = 256, 384
CODE = 1.0 / 255.0
failures = []


def check(name, condition, detail):
    print(f"{'PASS' if condition else 'FAIL'}  {name}: {detail}")
    if not condition:
        failures.append(name)


def grey(y_nits):
    return np.repeat(y_nits[..., None], 3, axis=2) / WGT.sum()


def from_q(q):
    return pq_decode(np.asarray(q) / 1023.0)


source = np.full((H, W, 3), 0.18)
texture = nd.gaussian_filter(rng.standard_normal((H, W)), 1.2)
texture /= texture.std()
source_tex = np.clip(0.18 * (1 + 0.15 * texture), 0, 1)[..., None].repeat(3, 2)
q_base = 400.0 + 6.0 * texture
base = grey(from_q(q_base))

for gain in (1.0, 1.3, 1.6):
    r = M.frame_metrics(source_tex, grey(from_q(400.0 + gain * 6.0 * texture)), base, CODE)
    check(f"detail gain {gain}", abs(r["detail_gain_s2"] - gain) < 0.02 and r["detail_orthogonal_s2"] < 1e-6,
          f"gain {r['detail_gain_s2']:.4f}, orthogonal {r['detail_orthogonal_s2']:.2e}")

tone = M.frame_metrics(source_tex, base * 1.3, base, CODE)
check("tone-only change is reported as a small projection gain and a mean shift",
      abs(tone["mean_ratio"] - 1.3) < 1e-9 and abs(tone["detail_gain_s2"] - 1.0) < 0.2,
      f"gain {tone['detail_gain_s2']:.3f} (PQ compresses a 1.3x exposure), mean ratio {tone['mean_ratio']:.3f}")

noise_only = M.frame_metrics(source_tex, grey(from_q(q_base + rng.normal(0, 3.0, q_base.shape))), base, CODE)
check("added noise raises orthogonal energy, not projection gain",
      abs(noise_only["detail_gain_s2"] - 1.0) < 0.05 and noise_only["detail_orthogonal_s2"] > 0.02,
      f"gain {noise_only['detail_gain_s2']:.3f}, orthogonal {noise_only['detail_orthogonal_s2']:.3f}")

ramp_q = np.tile(np.linspace(300, 340, W), (H, 1))
flat_source = np.clip((np.tile(np.linspace(0.5, 0.52, W), (H, 1)) ** 2.4)[..., None].repeat(3, 2), 0, 1)
smooth = grey(from_q(ramp_q))
banded = grey(from_q(np.floor(ramp_q / 4.0) * 4.0))
noisy = grey(from_q(ramp_q + rng.normal(0, 1.0, ramp_q.shape)))
r_smooth = M.frame_metrics(flat_source, smooth, smooth, CODE)
r_banded = M.frame_metrics(flat_source, banded, smooth, CODE)
r_noisy = M.frame_metrics(flat_source, noisy, smooth, CODE)
check("coherent contour: smooth 0, banded high, noise low",
      r_smooth["contour_density"] == 0 and r_banded["contour_density"] > 5 * max(r_noisy["contour_density"], 0.1),
      f"smooth {r_smooth['contour_density']:.2f}, banded {r_banded['contour_density']:.2f}, "
      f"noisy {r_noisy['contour_density']:.2f} per 1000 tested pixels")
check("flat step p99 sees 4-code steps", r_banded["flat_step_p99"] > 3.0 > r_smooth["flat_step_p99"],
      f"smooth {r_smooth['flat_step_p99']:.3f}, banded {r_banded['flat_step_p99']:.3f}")

noisy15 = grey(from_q(ramp_q + rng.normal(0, 1.5, ramp_q.shape)))
r_noise = M.frame_metrics(flat_source, noisy15, smooth, CODE)
check("flat noise recovers sigma 1.5 codes", abs(r_noise["flat_noise"] - 1.5 * 0.985) < 0.08,
      f"measured {r_noise['flat_noise']:.3f}; white noise minus its sigma-2 blur keeps std factor "
      f"sqrt(1 - 2/(16 pi) + 1/(32 pi)) = 0.985")

edge_source = np.where(np.arange(W)[None, :] < W // 2, 0.05, 0.6)[..., None].repeat(H, 0).repeat(3, 2)
edge_q = np.where(np.arange(W)[None, :] < W // 2, 250.0, 550.0).repeat(H, 0)
overshoot = edge_q.copy()
overshoot[:, W // 2:W // 2 + 4] += 20.0
r_halo = M.frame_metrics(edge_source, grey(from_q(overshoot)), grey(from_q(edge_q)), CODE)
r_clean = M.frame_metrics(edge_source, grey(from_q(edge_q)), grey(from_q(edge_q)), CODE)
check("halo overshoot recovers a 20-code overshoot", abs(r_halo["halo_overshoot_max"] - 20.0) < 1.0 and r_clean["halo_overshoot_max"] == 0,
      f"overshoot max {r_halo['halo_overshoot_max']:.2f}, identical {r_clean['halo_overshoot_max']:.2f}")
sharpened = edge_q.copy()
sharpened[:, W // 2 - 3:W // 2] -= 5.0
sharpened[:, W // 2:W // 2 + 3] += 5.0
r_inside = M.frame_metrics(edge_source, grey(from_q(np.clip(sharpened, 250, 550))), grey(from_q(edge_q)), CODE)
check("changes inside the baseline envelope are not halo", r_inside["halo_overshoot_max"] == 0,
      f"overshoot {r_inside['halo_overshoot_max']:.2f}, edge deviation diagnostic {r_inside['edge_deviation_p95']:.2f}")

shift = M.frame_metrics(source, base * 1.05, base, CODE)
check("drift reports +5 % mean", abs(shift["mean_ratio"] - 1.05) < 1e-9, f"ratio {shift['mean_ratio']:.6f}")

hot = base.copy()
hot[0, 0] = [1200.0, 10.0, 10.0]
r_hot = M.frame_metrics(source, hot, base, CODE)
check("per-channel peak violation is caught although luminance is below peak",
      r_hot["channel_over_peak_fraction"] > 0 and r_hot["max_channel_nits"] == 1200.0 and r_hot["peak_luminance_nits"] < 1000,
      f"max channel {r_hot['max_channel_nits']:.0f} nits, luminance {r_hot['peak_luminance_nits']:.0f} nits")
budget_source = np.full((H, W, 3), 0.2)
within = M.frame_metrics(budget_source, np.full((H, W, 3), 0.2 * 203 * 1.05), np.full((H, W, 3), 0.2 * 203 * 1.05), CODE)
check("budget use: +5 % over reference white is half of a 10 % budget", abs(within["budget_use"] - 0.5) < 1e-9,
      f"{within['budget_use']:.6f}")

colour = np.full((H, W, 3), [120.0, 60.0, 30.0])
r_colour = M.frame_metrics(source, colour, colour, CODE)
r_hue = M.frame_metrics(source, colour[..., [1, 0, 2]], colour, CODE)
r_black = M.frame_metrics(source, np.zeros_like(colour), colour, CODE)
check("hue unchanged for identical colour", r_colour["hue_p95_deg"] == 0 and r_colour["chroma_ratio"] == 1,
      f"{r_colour['hue_p95_deg']:.2e} deg")
check("hue detects a swapped primary", r_hue["hue_p95_deg"] > 10.0, f"{r_hue['hue_p95_deg']:.1f} deg")
check("blackened output is counted, not read as chroma", r_black["blackened_fraction"] == 1.0,
      f"blackened {r_black['blackened_fraction']:.2f}")

frames = [np.roll(source_tex, s, axis=1) for s in range(3)]
bases = [grey(from_q(np.roll(q_base, s, axis=1))) for s in range(3)]
steady = [grey(from_q(np.roll(q_base, s, axis=1) + 2.0)) for s in range(3)]
alternating = [grey(from_q(np.roll(q_base, s, axis=1) + (2.0 if s % 2 else -2.0))) for s in range(3)]
f_steady, f_alt = M.temporal_flicker(frames, steady, bases), M.temporal_flicker(frames, alternating, bases)
check("temporal: steady offset under motion is not flicker, alternating offset is",
      f_steady["flicker_mean"] < 0.3 and f_alt["flicker_mean"] > 3.0 and f_steady["flicker_coverage"] > 0.5,
      f"steady {f_steady['flicker_mean']:.3f}, alternating {f_alt['flicker_mean']:.3f}, coverage {f_steady['flicker_coverage']:.2f}")

print("\nall synthetic checks passed" if not failures else f"\nFAILED: {failures}")
raise SystemExit(1 if failures else 0)
