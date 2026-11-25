import argparse
import itertools
import json
import shutil
from pathlib import Path

import numpy as np

import rc_calibrate as C
from rc_temporal_response import decoded_frames, recover


def expansion(sample, record):
    y = np.einsum("c,cyx->yx", C.W, sample["images"][1], dtype=np.float64)
    return float(np.float32(record["amplitude"])) * y**5


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--fps", type=int, choices=(12, 24), default=24)
    parser.add_argument("--cadence", choices=("regular", "alternating"), default="regular")
    args = parser.parse_args()
    work = args.work
    work.mkdir(parents=True, exist_ok=True)
    if any(work.iterdir()):
        raise ValueError("use a fresh temporal evidence directory")
    count, width, height, ticks = 18 * args.fps, 320, 180, 48000
    if shutil.disk_usage(work).free < 3 * count * width * height * 36 + 2 * 1024**3:
        raise RuntimeError("insufficient joint temporal capture headroom")
    indices = np.arange(count)
    times = (indices if args.cadence == "regular" else 2 * (indices // 2) + .5 * (indices % 2)) / args.fps
    occupancy = np.minimum(np.clip(times - 1, 0, 1), np.clip(3.5 - times, 0, 1))
    fade = np.where(times < 6.5, np.clip(6 - times, 0, 1), 1)
    joint = np.minimum(np.clip((times - 7) / 1.5, 0, 1), np.clip((10.5 - times) / 1.5, 0, 1))
    cuts = (indices == 0) | (times == 6.5)
    flashes = (times >= 4.5) & (times < 14 / 3)
    flags = np.stack((cuts, flashes), axis=1).astype(int).tolist()
    decoder = C.ROOT / "cmake-build-director/_deps/ffmpegsdk-src/bin/ffmpeg.exe"
    encoder = shutil.which("ffmpeg")
    recipe = {"schema": "rc-temporal-joint/1", "scope": "forced calibration trajectory, not controller or teacher selection",
              "fps": args.fps, "cadence": args.cadence, "frames": count, "seconds": 18, "timebase": [1, ticks],
              "recovery_seconds": [0, .1, .5, 2], "ceiling": 1000, "amount": 1,
              "background_rectangle": [16, 32, 96, 144],
              "occupancy_seconds": [1, 2, 2.5, 3.5], "flash_seconds": [4.5, 14 / 3],
              "fade_seconds": [5, 6], "cut_return_seconds": 6.5, "joint_seconds": [7, 8.5, 9, 10.5],
              "joint_endpoint_multiplier": [1, .9], "joint_detail": [1.6, 1.3],
              "renderer_sha256": C.sha(C.BIN / "state_aware_gpu.exe"), "decoder_sha256": C.sha(decoder),
              "checker_sha256": C.sha(__file__), "measurement_helper_sha256": C.sha(C.__file__),
              "temporal_helper_sha256": C.sha(Path(__file__).with_name("rc_temporal_response.py")),
              "encoder_sha256": C.sha(encoder), "source_encoding": "libx264 CRF18 BT709 limited yuv420p; V^2.4 interpretation",
              "measurement": "all-frame FP32 capture, FP64 luminance/field, amplitude restored to FP32; explicit-left decoded RGB nits"}
    (work / "recipe.json").write_text(json.dumps(recipe, indent=2) + "\n")
    yy, xx = np.indices((110, 140))
    texture = .03 * ((xx // 4 + yy // 4) % 2 * 2 - 1)
    with (work / "source.rgb").open("wb") as stream:
        for index in range(count):
            frame = np.full((height, width, 3), .16, np.float32)
            frame[40:150, 160:300] += (.74 * occupancy[index] + texture)[..., None]
            frame *= fade[index]
            if flashes[index]:
                frame.fill(.9)
            np.rint(frame ** (1 / 2.4) * 255).astype(np.uint8).tofile(stream)
    period = ticks // args.fps
    pts = f"N*{period}" if args.cadence == "regular" else f"floor(N/2)*{2*period}+mod(N,2)*{period//2}"
    C.run([encoder, "-v", "error", "-nostdin", "-y", "-f", "rawvideo", "-pixel_format", "rgb24", "-video_size",
           f"{width}x{height}", "-framerate", args.fps, "-i", work / "source.rgb", "-vf",
           f"scale=in_range=pc:out_range=tv:out_color_matrix=bt709,format=yuv420p,settb=1/{ticks},setpts='{pts}'",
           "-threads", 1, "-c:v", "libx264", "-preset", "veryfast", "-crf", 18, "-fps_mode", "passthrough",
           "-enc_time_base", f"1:{ticks}", "-video_track_timescale", ticks, "-color_range", "tv", "-color_primaries", "bt709",
           "-color_trc", "bt709", "-colorspace", "bt709", "-bsf:v",
           "h264_metadata=colour_primaries=1:transfer_characteristics=1:matrix_coefficients=1:video_full_range_flag=0",
           work / "source.mp4"], work / "source-encode.log")
    source = {"name": "temporal_joint", "title": "synthetic_temporal_joint", "path": str(work.resolve() / "source.mp4"),
              "source_sha256": C.sha(work / "source.mp4"), "start": 0, "seconds": 18, "requested_start": 0,
              "crop": [width, height, 0, 0], "width": width}
    timing = json.loads(C.run([decoder.with_name("ffprobe.exe"), "-v", "error", "-select_streams", "v:0", "-show_frames",
                              "-show_entries", "frame=best_effort_timestamp,duration", "-of", "json", source["path"]],
                             work / "frame-times.json").stdout)["frames"]
    if len(timing) != count or any(int(r.get("duration", 0)) <= 0 for r in timing):
        raise ValueError("joint temporal frame durations or coverage unavailable")
    durations = np.array([r["duration"] / ticks for r in timing])
    (work / "manifest.json").write_text(json.dumps({"recipe": recipe, "source": source, "durations": durations.tolist()}, indent=2) + "\n")
    observed, _ = C.render(source, work / "analysis")
    if len(observed) != count or not np.allclose([r["pts"] * r["time_base"][0] / r["time_base"][1] for r in observed], times, rtol=0, atol=1/ticks):
        raise ValueError("joint temporal source timestamps changed")
    C.plan(work / "reference.plan", source, observed, flags, [[1, 1]] * count)
    reference, _ = C.render(source, work / "reference", work / "reference.plan", 1, True)
    reference_images = C.captures(work / "reference.stages", width, height)
    desired = np.array([float(np.float32(r["amplitude"])) for r in reference]) * (1 - .1 * joint)
    baseline_rows, baseline_native, baseline_images = None, None, None
    reports = []
    for tau in recipe["recovery_seconds"]:
        selected = desired.copy()
        for index in range(1, count):
            selected[index] = recover(selected[index-1], desired[index], times[index]-times[index-1], tau, cuts[index])
        controls = [[float(min(1, a / 1297)), float(1 - .5*j)] for a, j in zip(selected, joint)]
        prefix = work / f"tau-ms-{round(1000*tau)}"
        C.plan(prefix.with_suffix(".plan"), source, observed, flags, controls)
        output, _ = C.render(source, prefix, prefix.with_suffix(".plan"), 1, True)
        if [r["pts"] for r in output] != [r["pts"] for r in reference]:
            raise ValueError("joint temporal replay timeline changed")
        captures = C.captures(prefix.with_suffix(".stages"), width, height)
        rows = []
        for index, rgb in enumerate(decoded_frames(prefix.with_suffix(".mkv"), width, height, decoder)):
            if index >= count or not np.array_equal(captures[index]["images"][0], reference_images[index]["images"][0]):
                raise ValueError("joint temporal source or decoded coverage changed")
            actual = expansion(captures[index], output[index])
            target = expansion(reference_images[index], reference[index])
            matched = actual if tau == 0 else expansion(baseline_images[index], baseline_native[index])
            y0 = np.einsum("c,cyx->yx", C.W, captures[index]["images"][0], dtype=np.float64)
            delivered = np.einsum("c,cyx->yx", C.W, rgb)
            drift = float(np.mean((delivered - 203*y0)[32:144, 16:96]))
            residual = 0 if tau == 0 else drift - baseline_rows[index]["source_mapping_drift_nits"]
            event = index == 0 or cuts[index] or flashes[index] != flashes[max(0, index-1)]
            rows.append({"frame": index, "time": float(times[index]), "duration": float(durations[index]), "event": bool(event),
                         "desired_amplitude": float(desired[index]), "selected_amplitude": float(selected[index]), "actual_amplitude": output[index]["amplitude"],
                         "detail": output[index]["detail"], "target_field_mae_nits": float(np.abs(actual-target).mean()),
                         "matched_field_mae_nits": float(np.abs(actual-matched).mean()), "source_mapping_drift_nits": drift,
                         "matched_background_residual_nits": residual, "decoded_max_channel": float(rgb.max()),
                         "decoded_max_y": float(delivered.max())})
        if len(rows) != count:
            raise ValueError("joint temporal decoded frame count mismatch")
        for index in range(1, count):
            step = rows[index]["matched_background_residual_nits"] - rows[index-1]["matched_background_residual_nits"]
            rows[index]["matched_residual_step_nits"] = step
            rows[index]["matched_residual_rate_nits_per_second"] = step / float(times[index] - times[index-1])
        report = {"tau_seconds": tau, "caps_hold": all(r["decoded_max_channel"] <= 1000 and r["decoded_max_y"] <= 1000 for r in rows),
                  "duration_weighted_target_field_mae_nits": float(np.average([r["target_field_mae_nits"] for r in rows], weights=durations)),
                  "duration_weighted_matched_field_mae_nits": float(np.average([r["matched_field_mae_nits"] for r in rows], weights=durations)),
                  "max_nonevent_matched_background_step_nits": max(abs(r["matched_residual_step_nits"]) for r in rows[1:] if not r["event"]),
                  "max_tail_matched_background_residual_nits": max(abs(r["matched_background_residual_nits"]) for r in rows if r["time"] >= 16),
                  "plan_sha256": C.sha(prefix.with_suffix(".plan")), "encoded_sha256": C.sha(prefix.with_suffix(".mkv")), "rows": rows}
        reports.append(report)
        (work / "results.json").write_text(json.dumps({"recipe": recipe, "rows": reports}, indent=2, allow_nan=False) + "\n")
        print(json.dumps({k: v for k, v in report.items() if k != "rows"}), flush=True)
        if tau == 0:
            baseline_rows, baseline_native, baseline_images = rows, output, captures
        else:
            del captures
            prefix.with_suffix(".stages").unlink()
        if not report["caps_hold"]:
            raise AssertionError("joint temporal delivered ceiling failure")
    emit = int(np.flatnonzero(times == 6.5)[0])
    plan = (work / "tau-ms-0.plan").read_text().splitlines()
    header = plan[0].split()
    header[10] = str(observed[emit]["pts"])
    plan[0] = " ".join(header)
    (work / "preroll.plan").write_text("\n".join(plan) + "\n")
    replay, _ = C.render(source, work / "preroll", work / "preroll.plan", 0, True)
    keys = ("pts", "cut", "flash", "endpoint", "detail", "amplitude", "history", "white", "face_count", "face_coverage")
    state_equal = len(replay) == len(baseline_native) and all(all(a[k] == b[k] for k in keys) for a, b in zip(replay, baseline_native))
    decoded_count, maximum_error = 0, 0
    first = itertools.islice(decoded_frames(work / "tau-ms-0.mkv", width, height, decoder), emit, None)
    second = decoded_frames(work / "preroll.mkv", width, height, decoder)
    for a, b in itertools.zip_longest(first, second):
        if a is None or b is None:
            raise ValueError("preroll decoded coverage mismatch")
        maximum_error = max(maximum_error, float(np.max(np.abs(a-b))))
        decoded_count += 1
    receipt = {"state_equal": state_equal, "decoded_frames": decoded_count, "expected_frames": count-emit,
               "maximum_decoded_error_nits": maximum_error, "plan_sha256": C.sha(work / "preroll.plan"),
               "encoded_sha256": C.sha(work / "preroll.mkv")}
    (work / "preroll-result.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt), flush=True)
    if not state_equal or decoded_count != count-emit or maximum_error != 0:
        raise AssertionError("joint trajectory preroll differs from continuous rendering")
    del baseline_images, reference_images
    (work / "tau-ms-0.stages").unlink()
    (work / "reference.stages").unlink()
    (work / "source.rgb").unlink()


if __name__ == "__main__":
    main()
