import argparse
import json
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
WEIGHTS = np.array([0.2627002120112671, 0.6779980715188708, 0.0593017164698620])


def reference(source):
    height, width, _ = source.shape
    y = source.astype(np.float64) @ WEIGHTS
    v = y ** (1 / 2.4)
    pad = np.pad(v, 1, mode="edge")
    at = lambda dx, dy: pad[1 + dy:1 + dy + height, 1 + dx:1 + dx + width]
    box = sum(at(dx, dy) for dy in (-1, 0, 1) for dx in (-1, 0, 1)) / 9
    dx = -at(-1, -1) - 2 * at(-1, 0) - at(-1, 1) + at(1, -1) + 2 * at(1, 0) + at(1, 1)
    dy = -at(-1, -1) - 2 * at(0, -1) - at(1, -1) + at(-1, 1) + 2 * at(0, 1) + at(1, 1)
    blur = sum(at(dx, dy) * (2 if dx == 0 else 1) * (2 if dy == 0 else 1)
               for dy in (-1, 0, 1) for dx in (-1, 0, 1)) / 16
    grain = v - blur
    saturation = np.divide(source.max(axis=2), y, out=np.zeros_like(y), where=y > 0)
    fields = [v, y, v * v, np.abs(v - box), np.hypot(dx, dy) / np.sqrt(32), grain,
              grain * grain, saturation * WEIGHTS.min(), y ** 5, *source.transpose(2, 0, 1)]
    tile_x = np.searchsorted(np.arange(121) * width // 120, np.arange(0, width, 2), side="right") - 1
    tile_y = np.searchsorted(np.arange(69) * height // 68, np.arange(0, height, 2), side="right") - 1
    cells = (tile_y[:, None] * 120 + tile_x).ravel()
    count = np.bincount(cells, minlength=68 * 120)
    if np.any(count == 0):
        raise ValueError("empty source feature cell")
    m = [np.bincount(cells, weights=field[::2, ::2].ravel(), minlength=count.size) / count for field in fields]
    low, high = np.full(count.size, np.inf), np.full(count.size, -np.inf)
    np.minimum.at(low, cells, v[::2, ::2].ravel())
    np.maximum.at(high, cells, v[::2, ::2].ravel())
    result = np.stack([m[0], m[1], np.sqrt(np.maximum(0, m[2] - m[0] ** 2)), m[3], m[4],
                       np.sqrt(np.maximum(0, m[6] - m[5] ** 2)), high - low, m[7], m[8], *m[9:]]).reshape(12, 68, 120)
    grid = y.astype(np.float32)[::16, ::16]
    bins = np.clip((grid * 64).astype(int), 0, 63)
    histogram = np.bincount(bins.ravel(), minlength=64) / grid.size
    return result, y, histogram, grid


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("probe", type=Path)
    parser.add_argument("--work", type=Path, default=ROOT / "cmake-build-director/rc-v1/phase1")
    args = parser.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    reports = []
    rng = np.random.default_rng(20261116)
    for width, height in ((240, 136), (257, 145), (480, 272)):
        ramp = np.linspace(0, 1, width, dtype=np.float32)[None, :, None] * np.ones((height, 1, 3), np.float32)
        sources = [np.zeros_like(ramp), np.full_like(ramp, 0.2), np.full_like(ramp, 0.8),
                   ramp, rng.uniform(0.01, 0.99, (height, width, 3)).astype(np.float32)]
        sources.append(np.broadcast_to(np.array([0, 1, 0], np.float32), ramp.shape).copy())
        with tempfile.TemporaryDirectory(dir=args.work) as directory:
            folder = Path(directory)
            source = folder / "source.f32"
            np.ascontiguousarray(np.stack(sources).transpose(0, 3, 1, 2)).tofile(source)
            command = [str(args.probe), str(width), str(height), str(source), str(folder / "observed")]
            subprocess.run(command, check=True, capture_output=True, text=True, timeout=120,
                           creationflags=subprocess.BELOW_NORMAL_PRIORITY_CLASS if os.name == "nt" else 0)
            got = np.fromfile(folder / "observed.features", np.float32).reshape(len(sources), 12, 68, 120)
            stats = np.loadtxt(folder / "observed.observations")
            previous_hist = np.zeros(64)
            previous_grid = np.zeros(((height + 15) // 16, (width + 15) // 16))
            errors = []
            for index, frame in enumerate(sources):
                expected, y, histogram, grid = reference(frame)
                error = np.max(np.abs(got[index] - expected), axis=(1, 2))
                tolerance = np.full(12, 2e-5)
                tolerance[2] = 5e-4
                if np.any(error > tolerance):
                    raise AssertionError(f"feature parity {width}x{height} frame {index}: {error}")
                np.testing.assert_allclose(stats[index, :2], [y.mean(), np.mean(y ** 5)], atol=2e-6, rtol=0)
                np.testing.assert_allclose(stats[index, 5:], histogram, atol=2e-6, rtol=0)
                np.testing.assert_allclose(stats[index, 3:5], [np.abs(histogram - previous_hist).sum(),
                                                             3 * np.abs(grid - previous_grid).mean()], atol=2e-5, rtol=0)
                previous_hist, previous_grid = histogram, grid
                errors.append(error.tolist())
            reports.append({"width": width, "height": height, "frames": len(sources),
                            "max_channel_errors": np.max(errors, axis=0).tolist()})
            invalid = sources[0].copy()
            invalid[-1, -1, 0] = np.nan
            np.ascontiguousarray(invalid.transpose(2, 0, 1)).tofile(source)
            failed = subprocess.run(command, capture_output=True, timeout=30)
            if failed.returncode != 2:
                raise AssertionError("non-finite source was not rejected")
    result = {"status": "pass", "scope": "source feature and exact-domain histogram parity, not natural cut quality",
              "feature_tolerance": 2e-5, "encoded_std_tolerance": 5e-4,
              "moment_tolerance": 2e-6, "rows": reports}
    (args.work / "source-feature-parity.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
