"""Sampled D>J>V safety preflight with full-sequence ShotWhite state and native float outputs."""
import argparse
import hashlib
import json
import math
import re
import shutil
import subprocess
import tempfile
from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np

import calib2_preflight as P
import calib_features as C
import metrics as M
import render_ab as R

ROOT = Path(__file__).resolve().parents[2]
BIN = ROOT / "cmake-build-director/bin/Release"
LOOKS = (1.25, 1.6)
SECONDS = 6.0
APL_TOLERANCE = 1e-4
GAMUT_TOLERANCE_NITS = 1e-5


def digest(path):
    with Path(path).open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def probe_source(ffprobe, path):
    command = [ffprobe, "-v", "error", "-select_streams", "v:0", "-show_entries",
               "stream=width,height,pix_fmt,codec_name,r_frame_rate", "-of", "json", path]
    result = subprocess.run(command, check=True, capture_output=True, text=True)
    stream = json.loads(result.stdout)["streams"][0]
    stream["fps"] = float(Fraction(stream["r_frame_rate"]))
    return stream


def decode_window(shot, args, work):
    source = probe_source(args.ffprobe, shot["path"])
    source.update(path=shot["path"], crop=shot["crop"])
    command, height = R.decode_command(source, float(shot["start"]), SECONDS, hwaccel=True)
    command[command.index("-loglevel") + 1] = "verbose"
    raw = work / "source.gbr16"
    with raw.open("wb") as output, (work / "decode.log").open("wb") as log:
        result = subprocess.run(command, stdout=output, stderr=log)
    if result.returncode:
        raise RuntimeError(f"CUDA decode failed; retained log: {work / 'decode.log'}")
    frames, remainder = divmod(raw.stat().st_size, R.WIDTH * height * 6)
    expected = round(SECONDS * source["fps"])
    if remainder or frames == 0 or abs(frames - expected) > 1:
        raise RuntimeError(f"{shot['shot_id']}: decoded {frames} frames, {remainder} trailing bytes; expected {expected}")
    return raw, height, frames, source, command


def native_window(raw, height, frames, args, work):
    readings, dump = work / "observer.jsonl", work / "float.rgb"
    command = [str(args.native), str(R.WIDTH), str(height), str(raw), str(readings), "D>J>V",
               "--looks", ",".join(map(str, LOOKS)), "--sample-every", str(args.sample_every),
               "--dump", str(dump), "--white", "shot"]
    result = subprocess.run(command, capture_output=True, text=True)
    (work / "native.log").write_text(result.stdout + result.stderr, encoding="utf-8")
    if result.returncode:
        raise RuntimeError(f"Native observer failed; retained log: {work / 'native.log'}")
    completed = re.search(r"done: (\d+) frames", result.stderr)
    if completed is None or int(completed[1]) != frames:
        raise RuntimeError(f"Native observer did not confirm all {frames} input frames")
    rows = [json.loads(line) for line in readings.read_text().splitlines() if line.strip()]
    sampled = list(range(0, frames, args.sample_every))
    expected = [(frame, look) for frame in sampled for look in LOOKS]
    if len(rows) != len(expected):
        raise RuntimeError(f"Native observer returned {len(rows)} rows, expected {len(expected)}")
    for row, (frame, look) in zip(rows, expected):
        if row["frame"] != frame or abs(row["look"] - look) > 1e-5:
            raise RuntimeError(f"Native observer returned unexpected frame/look: {row}")
    expected_bytes = len(sampled) * (1 + len(LOOKS)) * 3 * height * R.WIDTH * 4
    if dump.stat().st_size != expected_bytes:
        raise RuntimeError(f"Native float dump is {dump.stat().st_size} bytes, expected {expected_bytes}")
    return dump, rows, sampled, command


def face_hue(source, baseline, candidate, faces):
    mask = np.zeros(source.shape[:2], dtype=bool)
    height, width = mask.shape
    for x0, y0, x1, y1 in faces["boxes_xyxy"]:
        mask[max(0, math.floor(y0)):min(height, math.ceil(y1)),
             max(0, math.floor(x0)):min(width, math.ceil(x1))] = True
    result = {"faces": faces["face_count"], "boxes_xyxy": faces["boxes_xyxy"],
              "scores": faces["scores"], "chromatic_pixels": 0,
              "hue_p95_deg": None, "hue_max_deg": None,
              "source_to_baseline_deg": None, "source_to_candidate_deg": None, "chroma_ratio": None}
    if not mask.any():
        return result
    s, b, c = source[mask] * 203.0, baseline[mask], candidate[mask]
    us, ub, uc = (M.uv(image) - M.D65_UV for image in (s, b, c))
    rs, rb, rc = (np.linalg.norm(uv, axis=-1) for uv in (us, ub, uc))
    valid = ((s @ M.WGT > 1.0) & (b @ M.WGT > 1.0) & (c @ M.WGT > 1.0) &
             (rs > 0.005) & (rb > 0.0025) & (rc > 0.0025))
    result["chromatic_pixels"] = int(valid.sum())
    if valid.any():
        delta = P.summarize(np.abs(P.angles(ub[valid], uc[valid])))
        result.update(hue_p95_deg=delta["p95"], hue_max_deg=delta["max"],
                      source_to_baseline_deg=P.summarize(np.abs(P.angles(us[valid], ub[valid]))),
                      source_to_candidate_deg=P.summarize(np.abs(P.angles(us[valid], uc[valid]))),
                      chroma_ratio=float(np.median(rc[valid] / rb[valid])))
    return result


def max_valid(values):
    valid = [value for value in values if value is not None and math.isfinite(value)]
    return max(valid) if valid else None


def max_stats(stats):
    present = [value for value in stats if value is not None]
    return {key: max_valid(value[key] for value in present) for key in ("p50", "p95", "p99", "max")} if present else None


def summarize_shot(shot, samples, frames, source, command, native_command, args, identity):
    skin = {"faces": sum(frame["skin"]["faces"] for frame in samples),
            "frames_with_faces": sum(frame["skin"]["faces"] > 0 for frame in samples),
            "chromatic_pixels": sum(frame["skin"]["chromatic_pixels"] for frame in samples),
            "hue_p95_deg": max_valid(frame["skin"]["hue_p95_deg"] for frame in samples),
            "hue_max_deg": max_valid(frame["skin"]["hue_max_deg"] for frame in samples),
            "source_to_baseline_deg": max_stats(frame["skin"]["source_to_baseline_deg"] for frame in samples),
            "source_to_candidate_deg": max_stats(frame["skin"]["source_to_candidate_deg"] for frame in samples)}
    violations = []
    for frame in samples:
        for look in LOOKS:
            value = frame["levels"][str(look)]
            reasons = []
            if value["apl_ratio"] is not None and value["apl_ratio"] > 1.1 + APL_TOLERANCE:
                reasons.append("APL budget")
            if value["outside_2020"] > 0:
                reasons.append("BT.2020 gamut")
            if value["nonfinite_components"]:
                reasons.append("nonfinite output")
            if reasons:
                violations.append({"frame": frame["frame"], "look": look, "reasons": reasons,
                                   "apl_ratio": value["apl_ratio"], "outside_2020": value["outside_2020"]})
    candidate = [sample["levels"]["1.6"] for sample in samples]
    return {"shot": shot["shot_id"], "title": shot["title"], "source": source,
            "start": shot["start"], "seconds": SECONDS, "order": "D>J>V", "white_policy": "shot",
            "looks": list(LOOKS), "sample_every": args.sample_every, "decoded_frames": frames,
            "sampled_frames": [sample["frame"] for sample in samples],
            "native_sha256": identity, "decode_command": command, "native_command": native_command,
            "apl_tolerance": APL_TOLERANCE, "gamut_tolerance_nits": GAMUT_TOLERANCE_NITS,
            "apl_ratio": max_valid(value["apl_ratio"] for value in candidate),
            "native_observer_apl_ratio": max_valid(value["native_observer"]["apl_ratio"] for value in candidate),
            "outside_2020": max(value["outside_2020"] for value in candidate),
            "outside_2020_strict": max(value["outside_2020_strict"] for value in candidate),
            "hue_p95": max_stats(sample["weighted_direction_change_degrees"] for sample in samples),
            "uv_hue": max_stats(sample["cie_uv_hue_change_degrees"] for sample in samples),
            "skin": skin, "violations": violations, "samples": samples}


def measure_shot(shot, args, detector, identity):
    work = Path(tempfile.mkdtemp(prefix=f"{shot['shot_id']}-", dir=args.work_dir))
    try:
        raw, height, frames, source, decode = decode_window(shot, args, work)
        dump, rows, sampled, native = native_window(raw, height, frames, args, work)
        samples = []
        image_count = 3 * height * R.WIDTH
        for index, frame in enumerate(sampled):
            values = np.fromfile(dump, dtype="<f4", count=3 * image_count,
                                 offset=index * 3 * image_count * 4).reshape(3, 3, height, R.WIDTH)
            linear, baseline, candidate = (value.transpose(1, 2, 0).astype(np.float64) for value in values)
            comparison = P.score(linear, baseline, candidate)
            faces = C.detect_faces(detector, raw, height, frame)
            levels = {}
            denominator = 203.0 * float((linear @ M.WGT).mean())
            for look_index, (look, output) in enumerate(zip(LOOKS, (baseline, candidate))):
                finite = np.isfinite(output)
                levels[str(look)] = {
                    "apl_ratio": float((output @ M.WGT).mean() / denominator) if denominator > 1e-12 else None,
                    "outside_2020": float((output < -GAMUT_TOLERANCE_NITS).any(axis=-1).mean()),
                    "outside_2020_strict": float((output < 0).any(axis=-1).mean()),
                    "nonfinite_components": int((~finite).sum()),
                    "max_channel_nits": float(output.max()), "min_channel_nits": float(output.min()),
                    "native_observer": rows[index * len(LOOKS) + look_index]}
            samples.append({"frame": frame, "relative_seconds": frame / source["fps"], "levels": levels,
                            "weighted_direction_change_degrees": comparison["weighted_direction_change_degrees"],
                            "cie_uv_hue_change_degrees": comparison["cie_uv_hue_change_degrees"],
                            "chromatic_pixels": comparison["fixed_chromatic_population"],
                            "lost_chromatic_pixels": comparison["lost_chromatic_pixels"],
                            "skin": face_hue(linear, baseline, candidate, faces)})
        result = summarize_shot(shot, samples, frames, source, decode, native, args, identity)
    except BaseException:
        print(f"Preflight failed; local diagnostic files retained in {work}", flush=True)
        raise
    shutil.rmtree(work)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shots", type=Path, default=Path("G:/state-aware/slider1/shots.json"))
    parser.add_argument("--output", type=Path, default=Path("G:/state-aware/slider1/preflight16.json"))
    parser.add_argument("--native", type=Path, default=BIN / "calib_observe.exe")
    parser.add_argument("--model", type=Path, default=ROOT / "ext/pycode/models/face_detection_yunet_2023mar.onnx")
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--ffprobe", default="ffprobe")
    parser.add_argument("--work-dir", type=Path, default=Path("C:/tmp/slider-preflight16"))
    parser.add_argument("--sample-every", type=int, default=12)
    args = parser.parse_args()
    if args.sample_every < 1 or args.work_dir.drive.upper() == "G:":
        parser.error("sample-every must be positive and work-dir must be on the local disk")
    shots = json.loads(args.shots.read_text())
    if len(shots) != 20 or len({shot["shot_id"] for shot in shots}) != 20:
        raise ValueError("The slider preflight requires exactly 20 distinct shots")
    R.FFMPEG = args.ffmpeg
    args.work_dir.mkdir(parents=True, exist_ok=True)
    detector = cv2.FaceDetectorYN.create(str(args.model), "", (640, 640), 0.6, 0.3, 5000)
    identity = digest(args.native)
    records = []
    for shot in shots:
        record = measure_shot(shot, args, detector, identity)
        records.append(record)
        (args.work_dir / "progress.json").write_text(json.dumps(records, indent=1, allow_nan=False))
        print(json.dumps({key: record[key] for key in ("shot", "decoded_frames", "sampled_frames", "apl_ratio",
                                                       "native_observer_apl_ratio", "outside_2020", "hue_p95",
                                                       "skin", "violations")}, allow_nan=False), flush=True)
    staging = args.output.with_suffix(".tmp")
    staging.write_text(json.dumps(records, indent=1, allow_nan=False))
    staging.replace(args.output)
    violations = [{"shot": record["shot"], **entry} for record in records for entry in record["violations"]]
    print(json.dumps({"shots": len(records), "sampled_frames": sum(len(record["samples"]) for record in records),
                      "apl_ratio_max": max_valid(record["apl_ratio"] for record in records),
                      "outside_2020_max": max(record["outside_2020"] for record in records),
                      "violations": violations}), flush=True)


if __name__ == "__main__":
    main()
