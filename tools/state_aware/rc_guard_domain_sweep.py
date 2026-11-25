import argparse
import json
import shutil
from pathlib import Path

import numpy as np

import rc_calibrate as C


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="minecraft")
    parser.add_argument("--targets", default="500,1000,2000")
    parser.add_argument("--work", type=Path, default=C.ROOT / "cmake-build-director/rc-v1/phase2")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.work
    manifest = json.loads((root / "manifest.json").read_text())
    source = next(s for s in manifest["sources"] if s["name"] == args.source)
    targets = [float(value) for value in args.targets.split(",")]
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError("use a new output directory; retained evidence must not be overwritten")
    protocol = {"schema": "rc-guard-domain/3", "source": source, "ceilings": targets, "target_fraction": .97,
                "packing": "rc-left/2", "model_chroma_hpos": 0, "decoded_chroma_hpos": 0,
                "iterations": 8, "chroma_attenuation": 1, "guard_probe_sha256": C.sha(C.BIN / "rc_guard_probe.exe"),
                "raw_input": "P010 limited BT.2020 NCL, ST2084, left chroma; declared before input",
                "encode": "hevc_nvenc p7 main10 vbr cq16 b:v0 bf0",
                "renderer_sha256": C.sha(C.BIN / "state_aware_gpu.exe"), "ffmpeg_sha256": C.sha(shutil.which("ffmpeg"))}
    (output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    rows = []
    for ceiling in targets:
        if not np.isfinite(ceiling) or ceiling < 500 or ceiling > 2000:
            raise ValueError("ceiling outside candidate domain")
        case = output / f"h-{int(ceiling)}"
        case.mkdir()
        observed_prefix = case / "analysis"
        if not observed_prefix.with_suffix(".jsonl").exists():
            observed, _ = C.render(source, observed_prefix)
            np.asarray([row["histogram"] for row in observed], np.float32).tofile(case / "histograms.f32")
            C.run([C.BIN / "rc_timeline.exe", case / "histograms.f32", case / "flags.txt"], case / "timeline.log")
        else:
            observed = C.rows(observed_prefix)
        flags = np.loadtxt(case / "flags.txt", dtype=int, ndmin=2).tolist()
        plan_path = case / "reference.plan"
        if not plan_path.exists():
            C.plan(plan_path, source, observed, flags, [[1, 1]] * len(observed), ceiling=ceiling)
        reference_prefix = case / "reference"
        if not reference_prefix.with_suffix(".stages").exists():
            C.render(source, reference_prefix, plan_path, dump_every=1)
        stage_path = reference_prefix.with_suffix(".stages")
        width = source["width"]
        crop_width, crop_height, _, _ = source["crop"]
        height = round(crop_height * width / crop_width / 2) * 2
        target = ceiling * .97
        guard_prefix = case / "guarded"
        if not guard_prefix.with_suffix(".jsonl").exists():
            C.run([C.BIN / "rc_guard_probe.exe", width, height, stage_path, guard_prefix, target, 8, 0, "--stages"],
                  case / "guard.log", timeout=600)
        p010 = guard_prefix.with_suffix(".p010")
        expected_bytes = len(observed) * width * height * 3
        if p010.stat().st_size != expected_bytes:
            raise ValueError("guarded P010 frame count mismatch")
        if [r["pts"] for r in C.rows(guard_prefix)] != [r["pts"] for r in C.rows(reference_prefix)]:
            raise ValueError("guarded PTS mismatch")
        rate = C.run([shutil.which("ffprobe"), "-v", "error", "-select_streams", "v:0", "-show_entries",
                      "stream=avg_frame_rate", "-of", "json", reference_prefix.with_suffix(".mkv")], case / "rate.log")
        fps = json.loads(rate.stdout)["streams"][0]["avg_frame_rate"]
        encoded = guard_prefix.with_suffix(".mkv")
        if not encoded.exists():
            C.run([shutil.which("ffmpeg"), "-v", "error", "-nostdin", "-y", "-threads", "1", "-f", "rawvideo",
                   "-pixel_format", "p010le", "-video_size", f"{width}x{height}", "-framerate", fps,
                   "-color_primaries", "bt2020", "-color_trc", "smpte2084", "-colorspace", "bt2020nc",
                   "-color_range", "tv", "-chroma_sample_location", "left",
                   "-i", p010, "-frames:v", len(observed), "-c:v", "hevc_nvenc", "-preset", "p7",
                   "-profile:v", "main10", "-rc", "vbr", "-cq", "16", "-b:v", "0", "-bf", "0", "-color_primaries", "bt2020",
                   "-color_trc", "smpte2084", "-colorspace", "bt2020nc", "-color_range", "tv",
                   "-bsf:v", "hevc_metadata=colour_primaries=9:transfer_characteristics=16:matrix_coefficients=9:video_full_range_flag=0:chroma_sample_loc_type=0",
                   encoded], case / "encode.log", timeout=300)
        decoded = C.decoded_bounds(encoded, width, height, chroma_hpos=0)
        native = json.loads((case / "guard.log").read_text().splitlines()[-1])
        report = {"ceiling": ceiling, "guard_target": target, "frames": len(observed), "decoded": decoded,
                  "native": native, "caps_hold": decoded["decoded_frames"] == len(observed) and
                  decoded["decoded_max_channel"] <= ceiling and decoded["decoded_max_y"] <= ceiling,
                  "source_sha256": source["source_sha256"], "renderer_sha256": protocol["renderer_sha256"]}
        rows.append(report)
        (output / "results.json").write_text(json.dumps({"scope": "candidate 0.97*H left-pack ray guard, not a frozen contract",
                                                       "protocol": protocol, "rows": rows}, indent=2) + "\n")
        stage_path.unlink(missing_ok=True)
        p010.unlink(missing_ok=True)
        print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
