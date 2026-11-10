"""Exercise runtime budget/AMP_MAX behavior against real native CUDA executables.

Run after building state_aware_chain, state_aware_stream and v4_probe:
    python budget_control_check.py --bin-dir cmake-build-director/bin/Release
Optional --baseline-bin compares unchanged-default outputs with pre-change executables.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np


W, H = 96, 64
LUMA = np.array([0.2627002120112671, 0.6779980715188708, 0.0593017164698620])


def run(command, env, data=None):
    result = subprocess.run([str(v) for v in command], input=data, capture_output=True, env=env, timeout=120)
    if result.returncode:
        raise RuntimeError(f"{command[0]} exited {result.returncode}: {result.stderr.decode(errors='replace')}")
    return result.stdout


def read_image(path):
    values = np.fromfile(path, dtype=np.float32)
    if values.size != 3 * H * W:
        raise AssertionError(f"wrong output size: {path}")
    return values.reshape(3, H, W)


def check(bin_dir, baseline_bin=None):
    bin_dir = bin_dir.resolve()
    env = dict(os.environ, PATH=str(bin_dir) + os.pathsep + os.environ.get("PATH", ""))
    chain, stream, probe = (bin_dir / (name + ".exe") for name in
                            ("state_aware_chain", "state_aware_stream", "v4_probe"))
    for executable in (chain, stream, probe):
        if not executable.is_file():
            raise FileNotFoundError(executable)
    report = {"binaries": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (chain, stream, probe)},
              "neutral_cases": [], "texture_cases": [], "invalid_controls": 0, "default_parity": []}
    with tempfile.TemporaryDirectory(prefix="budget-control-") as temporary:
        work = Path(temporary)
        source, destination = work / "source.f32", work / "output.f32"
        base = [chain, "--input", source, "--width", W, "--height", H, "--output", destination]
        cases = ((0.0, 2.0, 1500.0, 1000.0), (0.8, 1.0, 700.0, 1000.0), (0.8, 1.1, 700.0, 1000.0),
                 (0.8, 1.6, 700.0, 1000.0), (0.8, 4.0, 300.0, 1000.0), (0.8, 4.0, 700.0, 1000.0),
                 (0.8, 4.0, 1500.0, 1000.0), (1.0, 10.0, 1500.0, 1000.0), (0.8, 2.0, 203.0, 1000.0),
                 (1.0, 10.0, 1500.0, 600.0), (1.0, 10.0, 4000.0, 2000.0), (1.0, 30.0, 6000.0, 4000.0),
                 (0.8, 4.0, 1500.0, 4000.0))
        for value, factor, amplitude, peak in cases:
            image = np.full((3, H, W), value, dtype=np.float32)
            image.tofile(source)
            run([*base, "--order", "F", "--budget-factor", factor, "--amp-max", amplitude, "--display-peak", peak], env)
            output = read_image(destination)
            budget = factor * 203.0 * value
            expected = min(budget, 203.0 * value + (amplitude - 203.0) * value ** 5, peak)
            np.testing.assert_allclose(output, expected, rtol=2e-5, atol=2e-3)
            assert np.isfinite(output).all()
            report["neutral_cases"].append({"source": value, "budget_factor": factor, "amp_max": amplitude,
                                            "display_peak": peak, "expected_nits": expected,
                                            "actual_nits": float(output.mean())})
        image = np.full((3, H, W), .5, dtype=np.float32)
        image.tofile(source)
        probe_out = work / "probe"
        probe_out.mkdir()
        run([probe, W, H, source, probe_out, "1.25", "none", "--budget-factor", "1.6", "--amp-max", "1500"], env)
        observed_budget = np.fromfile(probe_out / "budget.f32", dtype=np.float32)
        np.testing.assert_allclose(observed_budget, [1.6 * 203.0 * .5], rtol=2e-5)
        report["probe_budget_nits"] = float(observed_budget[0])

        x, y = np.meshgrid(np.arange(W), np.arange(H))
        texture = np.full((3, H, W), .08, dtype=np.float32)
        texture[:, :, 3 * W // 4:] = .75
        texture[:, 12:28, 12:35] = np.array([.32, .12, .07], dtype=np.float32)[:, None, None]
        texture[:, 34:50, 35:60] = np.array([.03, .18, .42], dtype=np.float32)[:, None, None]
        texture = np.clip(texture + (.012 * np.sin(x * .73) * np.cos(y * .49))[None], 0, 1).astype(np.float32)
        texture.tofile(source)
        source_mean = float(np.einsum("c,chw->hw", LUMA, texture).mean())
        for order in ("F", "V", "D>J>V"):
            for factor, amplitude, peak in ((1.0, 700.0, 1000.0), (1.1, 700.0, 1000.0), (1.6, 700.0, 1000.0),
                                            (1.6, 1500.0, 1000.0), (4.0, 1500.0, 1000.0), (4.0, 1500.0, 600.0),
                                            (8.0, 4000.0, 2000.0), (16.0, 6000.0, 4000.0)):
                run([*base, "--order", order, "--deband-floor", "4", "--budget-factor", factor,
                     "--amp-max", amplitude, "--display-peak", peak], env)
                output = read_image(destination)
                mean = float(np.einsum("c,chw->hw", LUMA, output).mean())
                budget = factor * 203.0 * source_mean
                assert np.isfinite(output).all()
                assert output.min() >= -1e-4 and output.max() <= peak * 1.00001, (order, peak, float(output.max()))
                assert mean <= budget * 1.0001 + 1e-4, (order, factor, mean, budget)
                report["texture_cases"].append({"order": order, "budget_factor": factor, "amp_max": amplitude,
                                                "display_peak": peak, "mean_nits": mean, "budget_nits": budget,
                                                "max_channel_nits": float(output.max())})
            run([*base, "--order", order, "--deband-floor", "4"], env)
            default = destination.read_bytes()
            run([*base, "--order", order, "--deband-floor", "4",
                 "--budget-factor", "1.6", "--amp-max", "1500", "--display-peak", "1000"], env)
            assert default == destination.read_bytes(), (order, "implicit/explicit defaults differ")
            if baseline_bin is not None:
                run([*base, "--order", order, "--deband-floor", "4", "--budget-factor", "1.1", "--amp-max", "700"], env)
                legacy = destination.read_bytes()
                old_destination = work / "old.f32"
                run([baseline_bin / chain.name, "--input", source, "--width", W, "--height", H,
                     "--order", order, "--deband-floor", "4", "--output", old_destination], env)
                assert legacy == old_destination.read_bytes(), (order, "pre-change 1.1/700 output differs")
            report["default_parity"].append({"order": order, "explicit_defaults": "identical",
                                              "pre_change_at_1.1_700": "identical" if baseline_bin is not None else "not requested"})

        raw = np.full((2, 3, H, W), 30000, dtype="<u2").tobytes()
        stream_args = [stream, W, H, "D>J>V", "1.6", "4", "1", "1.25", "1500"]
        implicit = run([stream, W, H], env, raw)
        explicit = run([*stream_args, "--budget-factor", "1.6", "--display-peak", "1000"], env, raw)
        assert implicit == explicit
        assert len(implicit) == len(raw)
        assert run([stream, W, H, "--display-peak", "1000"], env, raw) == implicit
        raw_hi = np.full((2, 3, H, W), 60000, dtype="<u2").tobytes()
        bright = run([*stream_args[:-1], "4000", "--budget-factor", "8", "--display-peak", "4000"], env, raw_hi)
        assert bright != run([stream, W, H], env, raw_hi)
        legacy_args = [*stream_args[:-1], "700"]
        legacy = run([*legacy_args, "--budget-factor", "1.1"], env, raw)
        assert legacy != implicit
        if baseline_bin is not None:
            assert legacy == run([baseline_bin / stream.name, *legacy_args[1:]], env, raw)
        report["stream_default_parity"] = "identical"

        for value in ("nan", "inf", "-inf", "0.9", "-1", "1e38", "1.1junk", ""):
            for command in ([stream, W, H, "--budget-factor", value],
                            [*base, "--order", "F", "--budget-factor", value]):
                destination.unlink(missing_ok=True)
                result = subprocess.run([str(v) for v in command], input=b"", capture_output=True,
                                        env=env, timeout=15)
                assert result.returncode != 0 and not destination.exists(), value
                report["invalid_controls"] += 1
        for value in ("nan", "inf", "202", "1e38", "700junk"):
            for command in ([*stream_args[:-1], value],
                            [*base, "--order", "F", "--amp-max", value]):
                destination.unlink(missing_ok=True)
                result = subprocess.run([str(v) for v in command], input=b"", capture_output=True,
                                        env=env, timeout=15)
                assert result.returncode != 0 and not destination.exists(), value
                report["invalid_controls"] += 1
        for value in ("nan", "inf", "203", "100", "10001", "1e38", "1000junk", ""):
            for command in ([stream, W, H, "--display-peak", value],
                            [*base, "--order", "F", "--display-peak", value]):
                destination.unlink(missing_ok=True)
                result = subprocess.run([str(v) for v in command], input=b"", capture_output=True,
                                        env=env, timeout=15)
                assert result.returncode != 0 and not destination.exists(), value
                report["invalid_controls"] += 1
        report["status"] = "PASS"
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bin-dir", type=Path, default=Path("cmake-build-director/bin/Release"))
    parser.add_argument("--baseline-bin", type=Path)
    args = parser.parse_args()
    print(json.dumps(check(args.bin_dir, args.baseline_bin.resolve() if args.baseline_bin else None), indent=1))


if __name__ == "__main__":
    main()
