import argparse
import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def run(command, log, expect_success=True):
    try:
        result = subprocess.run([str(value) for value in command], capture_output=True, text=True, timeout=120,
                                creationflags=subprocess.BELOW_NORMAL_PRIORITY_CLASS if os.name == "nt" else 0)
    except subprocess.TimeoutExpired as error:
        text = lambda value: value.decode(errors="replace") if isinstance(value, bytes) else value or ""
        log.write_text(text(error.stdout) + text(error.stderr) + "\nTIMEOUT: 120 seconds\n")
        raise RuntimeError(f"native smoke timed out; retained diagnostics: {log}") from error
    log.write_text(result.stdout + result.stderr)
    if expect_success and result.returncode:
        raise RuntimeError(f"command failed ({result.returncode}): {log}\n{result.stderr}")
    if not expect_success and result.returncode == 0:
        raise AssertionError(f"invalid request accepted: {command}")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("gpu", type=Path)
    parser.add_argument("--work", type=Path, default=ROOT / "cmake-build-director/rc-v1/phase1/native-smoke")
    parser.add_argument("--face", action="store_true")
    args = parser.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(args.work).free < 2 * 1024 ** 3:
        raise RuntimeError("less than 2 GiB free; refusing native smoke")
    ffmpeg, ffprobe = shutil.which("ffmpeg"), shutil.which("ffprobe")
    if not ffmpeg or not ffprobe:
        raise RuntimeError("FFmpeg tools unavailable")
    source = args.work / "source.mp4"
    input_args = ["-loop", "1", "-framerate", "24", "-i", str(ROOT / "ext/samples/mpv-shot0006.jpg"),
                  "-vf", "scale=320:180:in_range=pc:out_range=tv"] if args.face else [
                  "-f", "lavfi", "-i", "testsrc2=size=320x180:rate=24"]
    run([ffmpeg, "-v", "error", "-nostdin", "-y", *input_args,
         "-frames:v", "16", "-threads", "1", "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
         "-pix_fmt", "yuv420p", "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709",
         "-color_range", "tv", "-bsf:v",
         "h264_metadata=colour_primaries=1:transfer_characteristics=1:matrix_coefficients=1:video_full_range_flag=0",
         source], args.work / "source-encode.log")
    probe = json.loads(run([ffprobe, "-v", "error", "-select_streams", "v:0", "-show_streams", "-show_frames",
                           "-of", "json", source], args.work / "source-probe.json").stdout)
    stream = probe["streams"][0]
    if (stream.get("color_primaries"),stream.get("color_transfer"),stream.get("color_space"),stream.get("color_range")) != ("bt709","bt709","bt709","tv"):
        raise AssertionError("synthetic source VUI does not match declared source contract")
    frames = probe["frames"]
    pts = [int(frame["best_effort_timestamp"]) for frame in frames]
    time_base = list(map(int, stream["time_base"].split("/")))
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    reports = []

    def plan(name, chroma=1.25, strength=0.25, amount=1, emit=None, malformed=None):
        header = ["SDRC1", source_hash, *time_base, 0, 0, 320, 180, 320, 180,
                  pts[0] if emit is None else emit, len(pts)]
        settings = [amount, chroma, 1, strength, 1000, 1, 1]
        rows = [[timestamp, int(i in (0, 10)), int(i == 5), 1, 1] for i, timestamp in enumerate(pts)]
        if malformed == "nan":
            rows[3][-1] = "nan"
        if malformed == "source":
            header[1] = "0" * 64
        if malformed == "timestamp":
            rows[3][0] += 1
        if malformed == "reset":
            rows[0][1] = 0
        if malformed == "geometry":
            header[8] = 322
        if malformed == "window":
            header[10] = pts[8] + 1
        if malformed == "version":
            header[0] = "SDRC2"
        target = args.work / f"{name}.plan"
        target.write_text("\n".join(" ".join(map(str, row)) for row in [header, settings, *rows]) + "\n")
        return target

    def evaluate(name, plan_path=None, look=1.25, emit=None, succeeds=True):
        prefix = args.work / name
        command = [args.gpu, "--input", source, "--output", prefix.with_suffix(".mkv"), "--width", "320",
                   "--rc-observe", prefix, "--look", str(look), "--dump-pq", prefix.with_suffix(".pq16")]
        if plan_path:
            command += ["--rc-plan", plan_path]
        result = run(command, prefix.with_suffix(".log"), succeeds)
        if not succeeds:
            return result
        rows = [json.loads(line) for line in prefix.with_suffix(".jsonl").read_text().splitlines()]
        if len(rows) != 16 or any(row["ptw_strength"] != 0.25 for row in rows):
            raise AssertionError("RC default strength or frame coverage changed")
        if any(row["ceiling"] != 1000 or row["output_max_channel"] > 1000.001 for row in rows):
            raise AssertionError("RC ceiling authority violated")
        image = np.fromfile(prefix.with_suffix(".pq16"), np.uint16).reshape(-1, 3, 180, 320)
        reports.append({"case": name, "frames": len(image), "ptw_strength": rows[0]["ptw_strength"],
                        "max_channel": max(row["output_max_channel"] for row in rows)})
        return rows, image

    evaluate("default_chroma_low", look=1)
    evaluate("default_chroma_high", look=1.5)
    full_rows, full = evaluate("full", plan("full"))
    replay_rows, replay = evaluate("replay", plan("replay", emit=pts[8]))
    if not np.array_equal(full[8:], replay):
        raise AssertionError("preroll reconstruction changed PQ pixels")
    for first, second in zip(full_rows, replay_rows):
        if first != second:
            raise AssertionError("reconstructed state/control evidence differs")
    if full_rows[5]["white"] != full_rows[4]["white"]:
        raise AssertionError("explicit flash changed held white")
    if [row["frame"] for row in full_rows if row["face_update"]] != [0, 12]:
        raise AssertionError("pinned face cadence changed")
    if args.face and not any(row["face_count"] > 0 and row["face_coverage"] > 0 for row in full_rows):
        raise AssertionError("face fixture did not exercise the pinned policy")
    zero_rows, _ = evaluate("zero", plan("zero", amount=0))
    if any(row["endpoint"] != 203 or row["detail"] != 1 or row["amplitude"] != 0 for row in zero_rows):
        raise AssertionError("zero amount did not override model operating point")
    failures = ("nan", "source", "timestamp", "reset", "geometry", "window", "version")
    for kind in failures:
        evaluate(f"invalid_{kind}", plan(f"invalid_{kind}", malformed=kind), succeeds=False)
    output = json.loads(run([ffprobe,"-v","error","-select_streams","v:0","-show_streams","-of","json",
                             args.work/"full.mkv"],args.work/"output-probe.json").stdout)["streams"][0]
    if (output.get("color_transfer"),output.get("color_primaries"),output.get("color_space")) != ("smpte2084","bt2020","bt2020nc"):
        raise AssertionError("HDR signalling mismatch")
    result = {"status":"pass","scope":"synthetic standalone RC profile, controls, resets/preroll and failures; not RC qualification",
              "source_sha256":source_hash,"renderer_sha256":hashlib.sha256(args.gpu.read_bytes()).hexdigest(),
              "rows":reports,"preroll_pq_identical":True,"face_fixture":args.face,"failure_cases":list(failures)}
    (args.work/"result.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
