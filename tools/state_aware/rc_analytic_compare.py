import argparse
import itertools
import json
import shutil
from pathlib import Path

import numpy as np

import rc_calibrate as C
from rc_temporal_response import decoded_frames


def delivery_difference(first, second, width, height, decoder, times, durations):
    rows = []
    previous = None
    for index, (baseline, candidate) in enumerate(itertools.zip_longest(
            decoded_frames(first, width, height, decoder), decoded_frames(second, width, height, decoder))):
        if baseline is None or candidate is None or index >= len(times):
            raise ValueError("analytic delivered comparison coverage mismatch")
        delta = candidate - baseline
        y_delta = np.einsum("c,cyx->yx", C.W, delta)
        rows.append({"frame": index, "rgb_mae_nits": float(np.abs(delta).mean()), "rgb_max_error_nits": float(np.abs(delta).max()),
                     "Y_mae_nits": float(np.abs(y_delta).mean()), "Y_signed_mean_nits": float(y_delta.mean()),
                     "Y_max_error_nits": float(np.abs(y_delta).max()),
                     "uncompensated_Y_residual_step_mae_nits": float(np.abs(y_delta-previous).mean()) if previous is not None else None})
        previous = y_delta
    if len(rows) != len(times):
        raise ValueError("missing analytic delivered comparison frames")
    return {"scope": "source-moment minus reference-moment delivered output; temporal residual is not motion-compensated",
            "duration_weighted_rgb_mae_nits": float(np.average([r["rgb_mae_nits"] for r in rows], weights=durations)),
            "duration_weighted_Y_mae_nits": float(np.average([r["Y_mae_nits"] for r in rows], weights=durations)),
            "max_rgb_error_nits": max(r["rgb_max_error_nits"] for r in rows),
            "max_Y_error_nits": max(r["Y_max_error_nits"] for r in rows), "rows": rows}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True)
    parser.add_argument("--work", type=Path, required=True)
    args = parser.parse_args()
    root = C.ROOT / "cmake-build-director/rc-v1/phase2"
    manifest = json.loads((root / "manifest.json").read_text())
    source = next(s for s in manifest["sources"] if s["name"] == args.source)
    observed = C.rows(root / args.source / "analysis")
    flags = np.loadtxt(root / args.source / "flags.txt", dtype=int, ndmin=2).tolist()
    if len(flags) != len(observed):
        raise ValueError("analytic comparison timeline coverage mismatch")
    work = args.work
    work.mkdir(parents=True, exist_ok=True)
    if any(work.iterdir()):
        raise ValueError("use a fresh analytic evidence directory")
    if shutil.disk_usage(work).free < 3 * 1024**3:
        raise RuntimeError("insufficient analytic capture headroom")
    decoder = C.ROOT / "cmake-build-director/_deps/ffmpegsdk-src/bin/ffmpeg.exe"
    width = source["width"]
    height = round(source["crop"][1] * width / source["crop"][0] / 2) * 2
    protocol = {"schema": "rc-analytic-comparison/1", "scope": "native calibration, not teacher selection or learned benefit",
                "source": source, "amounts": [.25, .5], "detail": 1.6, "ceiling": 1000,
                "source_amplitude": "min(1297,0.6*203*m1_source/m5_source), zero on empty support",
                "reference_amplitude": "native N1500/J1.6/H1000 reference, shared target measurement only",
                "settings": "chroma1.25/PTWOn.25/protectionsOn, pinned native face policy",
                "stage_sampling": "every sixth frame from state origin; field error and colour/detail diagnostics before encoding guard",
                "delivery": "rc-lossless-left/1; explicit-left decoder", "timing": "diagnostic, not controller-cost qualification",
                "checker_sha256": C.sha(__file__), "helper_sha256": C.sha(C.__file__),
                "decode_helper_sha256": C.sha(Path(__file__).with_name("rc_temporal_response.py")),
                "renderer_sha256": C.sha(C.BIN / "state_aware_gpu.exe"), "decoder_sha256": C.sha(decoder),
                "analysis_sha256": C.sha(root / args.source / "analysis.jsonl"), "flags_sha256": C.sha(root / args.source / "flags.txt")}
    (work / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    reference_prefix = work / "reference"
    C.plan(reference_prefix.with_suffix(".plan"), source, observed, flags, [[1, 1]] * len(observed))
    reference, native = C.render(source, reference_prefix, reference_prefix.with_suffix(".plan"), 6, True)
    if [r["pts"] for r in reference] != [r["pts"] for r in observed]:
        raise ValueError("analytic reference timeline changed")
    times = np.array([r["pts"] * r["time_base"][0] / r["time_base"][1] for r in reference])
    durations = np.r_[np.diff(times), native["fps_den"] / native["fps_num"]]
    if np.any(durations <= 0):
        raise ValueError("analytic comparison frame durations unavailable")
    source_amplitudes = [min(1297, .6 * 203 * float(np.float32(r["source_mean"])) / float(np.float32(r["source_m5"])))
                         if r["source_m5"] > 0 else 0 for r in observed]
    reference_amplitudes = [float(np.float32(r["amplitude"])) for r in reference]
    results = []
    for amount in protocol["amounts"]:
        suffix = f"u{round(100*amount):03}"
        for name, amplitudes in (("reference_moments", reference_amplitudes), ("source_moments", source_amplitudes)):
            prefix = work / f"{name}-{suffix}"
            controls = [[amount * amplitude / 1297, 1] for amplitude in amplitudes]
            C.plan(prefix.with_suffix(".plan"), source, observed, flags, controls, amount=amount)
            output, metrics = C.render(source, prefix, prefix.with_suffix(".plan"), 6, True)
            if [r["pts"] for r in output] != [r["pts"] for r in reference] or any(
                    a[key] != b[key] for a, b in zip(output, reference) for key in ("source_mean", "source_m5")):
                raise ValueError("analytic candidate source or timeline changed")
            measured = C.measure(source, prefix, output, reference_prefix, reference, amount, 0, decoder)
            result = {"policy": name, "amount": amount, "native": metrics, **measured,
                      "sampled_mean_field_mae_nits": float(np.mean([s["field_error_mean_nits"] for s in measured["samples"]])),
                      "sampled_max_field_error_nits": max(s["field_error_max_nits"] for s in measured["samples"]),
                      "mean_encoding_guard_loss_nits": float(np.mean([r["encoding_mean_loss_nits"] for r in output])),
                      "plan_sha256": C.sha(prefix.with_suffix(".plan")), "encoded_sha256": C.sha(prefix.with_suffix(".mkv"))}
            result["caps_hold"] = result["decoded_frames"] == len(reference) and result["decoded_max_channel"] <= 1000 and result["decoded_max_y"] <= 1000
            results.append(result)
            (work / "results.json").write_text(json.dumps({"protocol": protocol, "reference_native": native, "rows": results}, indent=2, allow_nan=False) + "\n")
            print(json.dumps({key: result[key] for key in ("policy", "amount", "sampled_mean_field_mae_nits", "sampled_max_field_error_nits", "caps_hold")}), flush=True)
            prefix.with_suffix(".stages").unlink()
            if not result["caps_hold"]:
                raise AssertionError("analytic candidate failed decoded cap")
        compared = delivery_difference(work / f"reference_moments-{suffix}.mkv", work / f"source_moments-{suffix}.mkv",
                                       width, height, decoder, times, durations)
        compared["amount"] = amount
        compared["encoded_sha256"] = {r["policy"]: r["encoded_sha256"] for r in results if r["amount"] == amount}
        (work / f"delivered-difference-{suffix}.json").write_text(json.dumps(compared, indent=2, allow_nan=False) + "\n")
        print(json.dumps({k: v for k, v in compared.items() if k != "rows"}), flush=True)
    reference_prefix.with_suffix(".stages").unlink()


if __name__ == "__main__":
    main()
