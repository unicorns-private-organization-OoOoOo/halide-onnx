import argparse
import json
import shutil
from pathlib import Path

import numpy as np

import rc_calibrate as C


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--target", type=float, default=970)
    parser.add_argument("--attenuation", type=float, default=1)
    parser.add_argument("--capture-prefix", type=Path)
    args = parser.parse_args()
    if not np.isfinite(args.target) or not 0 < args.target <= 1000 or not 0 <= args.attenuation <= 1:
        raise ValueError("invalid guard candidate")
    root = C.ROOT / "cmake-build-director/rc-v1/phase2"
    work = args.work
    work.mkdir(parents=True, exist_ok=True)
    if any(work.iterdir()):
        raise ValueError("use a new output directory; retained evidence must not be overwritten")
    manifest = json.loads((root / "manifest.json").read_text())
    source = next(s for s in manifest["sources"] if s["name"] == "minecraft")
    plan = root / "minecraft/reference.plan"
    expected = C.rows(root / "minecraft/reference")
    count, width = len(expected), source["width"]
    cw, ch, _, _ = source["crop"]
    height = round(ch * width / cw / 2) * 2
    if shutil.disk_usage(work).free < count * (8 + 9 * width * height * 4) + 2 * 1024**3:
        raise RuntimeError("insufficient disk headroom")
    ffmpeg = shutil.which("ffmpeg")
    protocol = {"schema": "rc-guard-clip/3", "scope": "complete calibration window, not full-title qualification",
                "source": source, "control_plan_sha256": C.sha(plan), "frames": count,
                "renderer_sha256": C.sha(C.BIN / "state_aware_gpu.exe"),
                "guard_probe_sha256": C.sha(C.BIN / "rc_guard_probe.exe"), "ffmpeg_sha256": C.sha(ffmpeg),
                "requested_ceiling": 1000, "model_target": args.target, "iterations": 8,
                "packing": "rc-left/2; horizontal 2i, vertical 2j+0.5", "decode_chroma_hpos": 0,
                "decode_chroma_vpos": 128, "output_siting": "left", "chroma_attenuation": args.attenuation,
                "guard": "scale f; chroma retention 1-(1-attenuation)*(1-f); identity where f=1",
                "selection": "fixed before evaluation; no retuning on failure",
                "encode": "hevc_nvenc p7 main10 vbr cq16 b:v0 bf0; no encode feedback",
                "raw_input": "P010 limited BT.2020 NCL, ST2084, left chroma; declared before input",
                "ffmpeg_version": C.run([ffmpeg, "-version"], work / "ffmpeg.log").stdout}
    (work / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    reference = args.capture_prefix or work / "reference"
    if args.capture_prefix:
        capture_protocol = json.loads((reference.parent / "protocol.json").read_text())
        for key in ("source", "control_plan_sha256", "renderer_sha256"):
            if capture_protocol[key] != protocol[key]:
                raise ValueError(f"capture identity mismatch: {key}")
        observed = C.rows(reference)
    else:
        observed, _ = C.render(source, reference, plan, dump_every=1)
    if [r["pts"] for r in observed] != [r["pts"] for r in expected]:
        raise RuntimeError("capture frame/PTS coverage mismatch")
    stages = reference.with_suffix(".stages")
    protocol["capture_sha256"] = C.sha(stages)
    (work / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    info = C.run([shutil.which("ffprobe"), "-v", "error", "-select_streams", "v:0", "-show_entries",
                  "stream=avg_frame_rate", "-of", "json", reference.with_suffix(".mkv")], work / "source-rate.log")
    fps = json.loads(info.stdout)["streams"][0]["avg_frame_rate"]
    native = {}
    for name, iterations in (("baseline", 0), ("guarded", 8)):
        prefix = work / name
        result = C.run([C.BIN / "rc_guard_probe.exe", width, height, stages, prefix, args.target,
                        iterations, 0, "--stages", args.attenuation], work / f"{name}.log", timeout=300)
        native[name] = json.loads(result.stdout)
        packed = prefix.with_suffix(".p010")
        if packed.stat().st_size != count * width * height * 3:
            raise RuntimeError("P010 frame coverage mismatch")
        if [r["pts"] for r in C.rows(prefix)] != [r["pts"] for r in observed]:
            raise RuntimeError("guard PTS mismatch")
        C.run([ffmpeg, "-hide_banner", "-loglevel", "verbose", "-nostdin", "-y", "-threads", "1", "-f", "rawvideo",
               "-pixel_format", "p010le", "-video_size", f"{width}x{height}", "-framerate", fps,
               "-color_primaries", "bt2020", "-color_trc", "smpte2084", "-colorspace", "bt2020nc",
               "-color_range", "tv", "-chroma_sample_location", "left",
               "-i", packed, "-frames:v", count, "-c:v", "hevc_nvenc", "-preset", "p7", "-profile:v", "main10",
               "-rc", "vbr", "-cq", "16", "-b:v", "0", "-bf", "0", "-color_primaries", "bt2020", "-color_trc", "smpte2084",
               "-colorspace", "bt2020nc", "-color_range", "tv", "-bsf:v",
               "hevc_metadata=colour_primaries=9:transfer_characteristics=16:matrix_coefficients=9:video_full_range_flag=0:chroma_sample_loc_type=0",
               prefix.with_suffix(".mkv")], work / f"{name}-encode.log")
        packed.unlink()
    bounds = {str(pos): C.decoded_bounds(work / "guarded.mkv", width, height, chroma_hpos=pos) for pos in (None, 0)}
    baseline_bounds = C.decoded_bounds(work / "baseline.mkv", width, height, chroma_hpos=0)
    if baseline_bounds["decoded_frames"] != count:
        raise RuntimeError("baseline decoded frame coverage mismatch")
    records = C.rows(work / "guarded")
    loss = np.array([r["mean_luminance_loss"] for r in records])
    report = {"protocol": protocol, "native": native, "decoded": bounds, "baseline_decoded": baseline_bounds,
              "caps_hold": all(d["decoded_frames"] == count and d["decoded_max_channel"] <= 1000 and
                               d["decoded_max_y"] <= 1000 for d in bounds.values()),
              "mean_luminance_loss_nits": float(loss.mean()), "max_mean_loss_step_nits": float(np.abs(np.diff(loss)).max()),
              "affected_fraction_range": [min(r["affected_fraction"] for r in records), max(r["affected_fraction"] for r in records)],
              "minimum_ray_scale": min(r["minimum_ray_scale"] for r in records), "guarded_sha256": C.sha(work / "guarded.mkv")}
    (work / "result.json").write_text(json.dumps(report, indent=2) + "\n")
    C.run([C.PYTHON, "-B", C.ROOT / "tools/state_aware/rc_guard_quality_check.py", "--work", work,
           "--reference", work / "baseline.mkv", "--expected-frames", count], work / "quality.log", timeout=300)
    if not args.capture_prefix:
        stages.unlink()
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
