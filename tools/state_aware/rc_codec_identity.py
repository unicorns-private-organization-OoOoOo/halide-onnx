import argparse
import json
import shutil
from pathlib import Path

import numpy as np

import rc_calibrate as C


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    base = C.ROOT / "cmake-build-director/rc-v1/phase2/minecraft/lossless-isolation"
    work = args.output
    work.mkdir(parents=True, exist_ok=True)
    if any(work.iterdir()):
        raise ValueError("use a new output directory; retained evidence must not be overwritten")
    width, height = 1920, 1036
    pixels = width * height
    source = np.fromfile(base / "source.p010", "<u2").astype(np.int32) >> 6
    reference = np.concatenate((source[:pixels], source[pixels::2], source[pixels + 1::2]))
    cases = {
        "explicit_qp0": ["-c:v", "hevc_nvenc", "-preset", "p7", "-tune", "lossless",
                         "-rc", "constqp", "-qp", "0", "-profile:v", "main10", "-bf", "0"],
        "ffv1_observer_control": ["-c:v", "ffv1", "-level", "3", "-pix_fmt", "yuv420p10le"],
    }
    protocol = {
        "schema": "rc-codec-identity/2",
        "scope": "codec sample identity attribution, not delivery-profile selection",
        "source_sha256": C.sha(base / "source.p010"),
        "decode": "native yuv420p10le planes, no P010 output conversion",
        "raw_input": "limited BT.2020 NCL ST2084 declared before input; unchanged retained P010 samples",
        "ffmpeg_sha256": C.sha(shutil.which("ffmpeg")),
        "cases": cases,
    }
    (work / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    records = []
    for name, options in cases.items():
        encoded = work / f"{name}.mkv"
        C.run([shutil.which("ffmpeg"), "-hide_banner", "-loglevel", "verbose", "-nostdin", "-y",
               "-threads", "1", "-f", "rawvideo", "-pixel_format", "p010le", "-video_size",
               f"{width}x{height}", "-framerate", "24", "-color_range", "tv", "-colorspace", "bt2020nc",
               "-color_trc", "smpte2084", "-color_primaries", "bt2020", "-chroma_sample_location", "left",
               "-i", base / "source.p010", "-frames:v", "1", *options,
               "-color_range", "tv", "-colorspace", "bt2020nc", "-color_trc", "smpte2084",
               "-color_primaries", "bt2020", "-chroma_sample_location", "left", encoded], work / f"{name}.encode.log")
        decoded = work / f"{name}.yuv420p10"
        C.run([shutil.which("ffmpeg"), "-hide_banner", "-loglevel", "verbose", "-nostdin", "-y",
               "-threads", "1", "-i", encoded, "-frames:v", "1", "-pix_fmt", "yuv420p10le",
               "-f", "rawvideo", decoded], work / f"{name}.decode.log")
        actual = np.fromfile(decoded, "<u2").astype(np.int32)
        if actual.shape != reference.shape:
            raise ValueError("decoded sample count mismatch")
        error = actual - reference
        record = {"case": name, "samples_equal": bool(np.array_equal(actual, reference)),
                  "max_code_error": int(np.max(np.abs(error))), "changed_samples": int(np.count_nonzero(error)),
                  "encoded_bytes": encoded.stat().st_size, "encoded_sha256": C.sha(encoded)}
        records.append(record)
        (work / "results.json").write_text(json.dumps({"protocol": protocol, "rows": records}, indent=2) + "\n")
        print(json.dumps(record), flush=True)
        decoded.unlink()
    if not all(row["samples_equal"] for row in records):
        raise AssertionError("declared-input lossless codec changed native P010 samples")


if __name__ == "__main__":
    main()
