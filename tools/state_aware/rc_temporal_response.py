import argparse
import json
import math
import shutil
import subprocess
from pathlib import Path

import numpy as np

import rc_calibrate as C


PQ = C.pq_decode(np.clip(np.arange(65536) / 65280, 0, 1))


def recover(previous, desired, dt, tau, reset=False):
    if reset or desired <= previous or tau == 0:
        return desired
    return previous - math.expm1(-dt / tau) * (desired - previous)


def decoded_frames(path, width, height, decoder):
    command = [decoder, "-v", "error", "-nostdin", "-threads", "1", "-i", path, "-map", "0:v:0", "-vf",
               "scale=in_color_matrix=bt2020:in_range=tv:out_range=pc:in_h_chr_pos=0:in_v_chr_pos=128:flags=lanczos+accurate_rnd+full_chroma_int+bitexact,format=gbrp16le",
               "-threads", "1", "-f", "rawvideo", "-"]
    with subprocess.Popen(list(map(str, command)), stdout=subprocess.PIPE, stderr=subprocess.PIPE) as process:
        try:
            while payload := process.stdout.read(width * height * 6):
                if len(payload) != width * height * 6:
                    raise ValueError("partial temporal delivery frame")
                yield PQ[np.frombuffer(payload, "<u2").reshape(3, height, width)[[2, 0, 1]]]
            error = process.stderr.read().decode(errors="replace")
            if process.wait():
                raise RuntimeError(error)
        finally:
            process.stdout.close()
            if process.poll() is None:
                process.terminate()
            process.wait()
            process.stderr.close()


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
    count, width, height, ticks = 22 * args.fps, 320, 180, 48000
    indices = np.arange(count)
    times = (indices if args.cadence == "regular" else 2 * (indices // 2) + .5 * (indices % 2)) / args.fps
    cuts = (indices == 0) | (times == 11.5)
    flashes = (times >= 1) & (times < 7 / 6)
    occupancy = (times >= .5) & (times < 1)
    black = (times >= 11.5) & (times < 12)
    flags = np.stack((cuts, flashes), axis=1).astype(int).tolist()
    decoder = C.ROOT / "cmake-build-director/_deps/ffmpegsdk-src/bin/ffmpeg.exe"
    ffprobe = decoder.with_name("ffprobe.exe")
    source_encoder = shutil.which("ffmpeg")
    recipe = {"schema": "rc-temporal-calibration/2", "frames": count, "width": width, "height": height,
              "fps": args.fps, "cadence": args.cadence, "seconds": 22, "timebase": [1, ticks],
              "events_seconds": {"occupancy_entry": .5, "occupancy_exit_flash_entry": 1,
                                 "flash_return": 7 / 6, "cut_to_black": 11.5, "zero_support_return": 12},
              "recovery_seconds": [0, .1, .5, 2], "J_normalized": 1, "amount": 1,
              "background_rectangle": [16, 32, 96, 144], "flash_amplitude": "immediate feasible reduction; no amplitude hold",
              "scope": "calibration-only source-fixed field/temporal tradeoff; no selected law or teacher",
              "renderer_sha256": C.sha(C.BIN / "state_aware_gpu.exe"), "decoder_sha256": C.sha(decoder),
              "source_encoder_sha256": C.sha(source_encoder), "source_encoding": "Gyan libx264 veryfast CRF18 yuv420p BT.709"}
    (work / "recipe.json").write_text(json.dumps(recipe, indent=2) + "\n")
    if shutil.disk_usage(work).free < 2 * count * width * height * 36 + 2 * 1024**3:
        raise RuntimeError("insufficient temporal capture disk headroom")
    with (work / "source.rgb").open("wb") as output:
        for index in range(count):
            frame = np.full((height, width, 3), 0 if black[index] else .16, np.float32)
            if occupancy[index]:
                frame[40:150, 160:300] = .9
            if flashes[index]:
                frame.fill(.9)
            np.rint(frame ** (1 / 2.4) * 255).astype(np.uint8).tofile(output)
    period = ticks // args.fps
    pts = f"N*{period}" if args.cadence == "regular" else f"floor(N/2)*{2*period}+mod(N,2)*{period//2}"
    C.run([source_encoder, "-v", "error", "-nostdin", "-y", "-f", "rawvideo", "-pixel_format", "rgb24", "-video_size",
           f"{width}x{height}", "-framerate", args.fps, "-i", work / "source.rgb", "-vf",
           f"scale=in_range=pc:out_range=tv:out_color_matrix=bt709,format=yuv420p,settb=1/{ticks},setpts='{pts}'",
           "-threads", "1", "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-fps_mode", "passthrough",
           "-enc_time_base", f"1:{ticks}", "-video_track_timescale", ticks, "-color_range", "tv", "-color_primaries", "bt709",
           "-color_trc", "bt709", "-colorspace", "bt709", "-bsf:v",
           "h264_metadata=colour_primaries=1:transfer_characteristics=1:matrix_coefficients=1:video_full_range_flag=0",
           work / "source.mp4"], work / "source-encode.log")
    source = {"name": "temporal_occupancy_v2", "title": "synthetic_temporal_calibration_v2",
              "path": str(work.resolve() / "source.mp4"), "source_sha256": C.sha(work / "source.mp4"),
              "start": 0, "seconds": 22, "requested_start": 0, "crop": [width, height, 0, 0], "width": width}
    info = C.run([ffprobe, "-v", "error", "-select_streams", "v:0", "-show_frames", "-show_entries",
                  "frame=best_effort_timestamp,duration", "-of", "json", source["path"]], work / "frame-times.json")
    timing = json.loads(info.stdout)["frames"]
    if len(timing) != count or any(int(row.get("duration", 0)) <= 0 for row in timing):
        raise ValueError("source frame durations/coverage unavailable")
    durations = np.array([row["duration"] / ticks for row in timing])
    (work / "manifest.json").write_text(json.dumps({"recipe": recipe, "source": source, "durations": durations.tolist()}, indent=2) + "\n")
    observed, _ = C.render(source, work / "analysis")
    actual_times = np.array([r["pts"] * r["time_base"][0] / r["time_base"][1] for r in observed])
    if len(observed) != count or not np.allclose(actual_times, times, rtol=0, atol=1/ticks):
        raise ValueError("native timestamps differ from the declared event schedule")
    C.plan(work / "reference.plan", source, observed, flags, [[1, 1]] * count)
    reference, _ = C.render(source, work / "reference", work / "reference.plan", dump_every=1, reference_delivery=True)
    amplitudes = np.array([r["amplitude"] for r in reference])
    reports = []
    ref_images = C.captures(work / "reference.stages", width, height)
    for tau in recipe["recovery_seconds"]:
        values = amplitudes.copy()
        for index in range(1, count):
            values[index] = recover(values[index-1], amplitudes[index], actual_times[index]-actual_times[index-1], tau, cuts[index])
        prefix = work / f"tau-ms-{round(1000*tau)}"
        C.plan(prefix.with_suffix(".plan"), source, observed, flags, [[float(a / 1297), 1] for a in values])
        output, _ = C.render(source, prefix, prefix.with_suffix(".plan"), dump_every=1, reference_delivery=True)
        if [r["pts"] for r in output] != [r["pts"] for r in reference]:
            raise ValueError("temporal replay timestamp mismatch")
        captures = C.captures(prefix.with_suffix(".stages"), width, height)
        rows = []
        for index, rgb in enumerate(decoded_frames(prefix.with_suffix(".mkv"), width, height, decoder)):
            if index >= count:
                raise ValueError("extra temporal delivery frames")
            ref = ref_images[index]["images"].astype(np.float64)
            candidate = captures[index]["images"].astype(np.float64)
            if not np.array_equal(ref[0], candidate[0]):
                raise ValueError("candidate source observation changed")
            y0 = np.einsum("c,cyx->yx", C.W, ref[0])
            yr = np.einsum("c,cyx->yx", C.W, ref[1])
            yc = np.einsum("c,cyx->yx", C.W, candidate[1])
            requested = amplitudes[index] * yr**5
            achieved = output[index]["amplitude"] * yc**5
            delta = achieved - requested
            delivered_y = np.einsum("c,cyx->yx", C.W, rgb)
            residual = float(np.mean((delivered_y - 203*y0)[32:144, 16:96]))
            rows.append({"frame": index, "time": float(actual_times[index]), "duration": float(durations[index]),
                         "cut": bool(cuts[index]), "flash": bool(flashes[index]), "occupancy": bool(occupancy[index]), "black": bool(black[index]),
                         "requested_amplitude": float(amplitudes[index]), "selected_amplitude": float(values[index]),
                         "achieved_amplitude": output[index]["amplitude"], "field_shortfall_nits": float(np.maximum(-delta, 0).mean()),
                         "field_overshoot_nits": float(np.maximum(delta, 0).mean()), "field_mae_nits": float(np.abs(delta).mean()),
                         "field_max_error_nits": float(np.abs(delta).max()), "relative_field_mae": float(np.abs(delta).mean()/requested.mean()) if requested.mean() > 0 else None,
                         "background_source_mapping_residual_nits": residual, "decoded_max_channel": float(rgb.max()),
                         "decoded_max_y": float(delivered_y.max())})
        if len(rows) != count:
            raise ValueError("missing temporal delivery frames")
        event_steps = [i for i in range(1, count) if cuts[i] or flashes[i] != flashes[i-1] or occupancy[i] != occupancy[i-1] or black[i] != black[i-1]]
        increments = [abs(rows[i]["background_source_mapping_residual_nits"]-rows[i-1]["background_source_mapping_residual_nits"])
                      for i in range(1, count) if i not in event_steps and not flashes[i]]
        report = {"tau_seconds": tau, "duration_weighted_field_mae_nits": float(np.average([r["field_mae_nits"] for r in rows], weights=durations)),
                  "duration_weighted_field_shortfall_nits": float(np.average([r["field_shortfall_nits"] for r in rows], weights=durations)),
                  "duration_weighted_field_overshoot_nits": float(np.average([r["field_overshoot_nits"] for r in rows], weights=durations)),
                  "max_nonevent_background_residual_step_nits": max(increments, default=0),
                  "events": [{"previous": rows[i-1], "current": rows[i]} for i in event_steps],
                  "caps_hold": all(r["decoded_max_channel"] <= 1000 and r["decoded_max_y"] <= 1000 for r in rows),
                  "source_sha256": source["source_sha256"], "encoded_sha256": C.sha(prefix.with_suffix(".mkv")), "rows": rows}
        reports.append(report)
        (work / "results.json").write_text(json.dumps({"recipe": recipe, "rows": reports}, indent=2, allow_nan=False) + "\n")
        print(json.dumps({k: v for k, v in report.items() if k not in ("events", "rows")}), flush=True)
        del captures, candidate, ref
        prefix.with_suffix(".stages").unlink()
        if not report["caps_hold"]:
            raise AssertionError("temporal encoded ceiling failure")
    del ref_images
    (work / "source.rgb").unlink()


if __name__ == "__main__":
    main()
