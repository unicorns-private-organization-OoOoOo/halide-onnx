import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ext/maths/experiments/v3_reference"))
sys.path.insert(0, str(ROOT / "ext/maths/experiments/v4_formation"))
import near_white_options as nwo
import path_to_white as ptw
import v3ref


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("probe", type=Path)
    parser.add_argument("--work", type=Path, default=ROOT / "cmake-build-director/rc-v1/phase1")
    args = parser.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    scene = nwo.scene()[0].reshape(64, 64, 3).astype(np.float32)
    rows = []
    with tempfile.TemporaryDirectory(dir=args.work) as directory:
        folder = Path(directory)
        source = folder / "source.f32"
        np.ascontiguousarray(scene.transpose(2, 0, 1)).tofile(source)

        def render(look, strength, endpoint=1500, fixes="ptw,taper,sky"):
            command = [str(args.probe), "64", "64", str(source), str(folder), str(look), fixes,
                       "1", "--amp-max", str(endpoint), "--ptw-strength", str(strength)]
            subprocess.run(command, check=True, capture_output=True, text=True, timeout=120,
                           creationflags=subprocess.BELOW_NORMAL_PRIORITY_CLASS if os.name == "nt" else 0)
            image = np.fromfile(folder / "v4.f32", np.float32).reshape(3, 64, 64).transpose(1, 2, 0)
            white = np.fromfile(folder / "white.f32", np.float32)
            budget = np.fromfile(folder / "budget.f32", np.float32)[0]
            premap = None if "ptw" not in fixes else np.fromfile(folder / "premap.f32", np.float32).reshape(5, 64, 64).transpose(1, 2, 0)
            if not np.isfinite(image).all() or image.min() < 0 or image.max() > 1000.001:
                raise AssertionError("formation output violates float bounds")
            return premap, image, white, budget

        for strength in (0, 0.25, 1):
            first, _, white, budget = render(1, strength)
            last, _, _, _ = render(1.5, strength)
            independence = float(np.max(np.abs(first - last)))
            if independence != 0:
                raise AssertionError(f"chroma request changed fixed-strength premap: {independence}")
            y = scene.astype(np.float64) @ v3ref.weights()
            amplitude = min(1297, max(0, (float(budget) - 203 * y.mean()) / np.mean(y ** 5)))
            target = np.minimum(1000, y * (203 + amplitude * y ** 4))
            expected, handoff, _ = ptw.premap(scene.astype(np.float64), target,
                                             (white[:3].astype(np.float64), float(white[3]), float(white[4])),
                                             strength, v3ref.weights())
            rgb_error = float(np.max(np.abs(first[..., :3] - expected)))
            handoff_error = float(np.max(np.abs(first[..., 3] - handoff)))
            if rgb_error > 1e-5 or handoff_error > 5e-5:
                raise AssertionError(f"PTW reference mismatch: {rgb_error}, {handoff_error}")
            if strength == 0 and np.max(np.abs(first[..., :3] - scene)) > 1e-6:
                raise AssertionError("On/zero strength changed tint")
            rows.append({"strength": strength, "premap_chroma_independence_max": independence,
                         "reference_rgb_max": rgb_error, "reference_handoff_max": handoff_error})

        zero, on, _, _ = render(1.5, 0)
        _, off, _, _ = render(1.5, 0, fixes="taper,sky")
        if not np.any(zero[..., 3] < 0.99) or np.max(np.abs(on - off)) <= 1e-4:
            raise AssertionError("fixture did not distinguish PTW Off from On/zero handoff")
        base = [str(args.probe), "64", "64", str(source), str(folder), "1.25", "ptw"]
        for value in ("nan", "inf", "-0.1", "1.1", "0.25junk"):
            result = subprocess.run(base + ["--ptw-strength", value], capture_output=True, timeout=10)
            if result.returncode != 2:
                raise AssertionError(f"invalid PTW strength not cleanly rejected: {value}")
    result = {"status": "pass", "scope": "synthetic PTW strength, handoff, chroma independence and domain checks",
              "rgb_tolerance": 1e-5, "handoff_tolerance": 5e-5, "rows": rows}
    (args.work / "ptw-control-parity.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
