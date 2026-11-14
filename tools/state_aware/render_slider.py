"""Render seven D>J>V look levels with fixed detail, shared HDR10 light metadata and provenance."""
import argparse
import datetime
import json
import shutil
import subprocess
import tempfile
import time
from fractions import Fraction
from pathlib import Path

import numpy as np

import render_ab as R
import render_calib2 as C

ROOT = Path(__file__).resolve().parents[2]
STREAM = ROOT / "cmake-build-director/bin/Release/state_aware_stream.exe"
ORDER = "D>J>V"
LOOKS = tuple(round(1.0 + i * 0.1, 1) for i in range(7))
SECONDS = 6.0


def executable(value):
    resolved = shutil.which(str(value)) or str(value)
    path = Path(resolved).resolve()
    if not path.is_file():
        raise ValueError(f"Executable not found: {value}")
    return str(path)


def source_info(shot, ffprobe):
    command = [ffprobe, "-v", "error", "-select_streams", "v:0", "-show_entries",
               "stream=width,height,pix_fmt,codec_name,r_frame_rate", "-of", "json", shot["path"]]
    metadata = json.loads(C.run_checked(command, f"probe {shot['shot_id']}"))["streams"][0]
    rate = Fraction(metadata["r_frame_rate"])
    metadata.update(path=shot["path"], crop=shot["crop"], fps=float(rate), title=shot["title"])
    return metadata, f"{rate.numerator}/{rate.denominator}"


def render_level(raw, height, frames, rate, look, work, detail_proof, budget_factor, amp_max):
    tag = f"look_{look:.1f}"
    hevc = work / f"{tag}.hevc"
    dump = work / f"{tag}.detail.f32"
    native_log, encode_log = work / f"{tag}.native.log", work / f"{tag}.encode.log"
    stream = [R.STREAM, str(R.WIDTH), str(height), ORDER, "1.6", "4", "1.0", str(look), str(amp_max)]
    if detail_proof:
        stream += ["ptw,taper,sky", "shot", str(work / f"{tag}.white.log"), str(dump), "12"]
    stream += ["--budget-factor", str(budget_factor)]
    encode = R.encode_command(height, rate, hevc)
    started = time.monotonic()
    frame_bytes = R.WIDTH * height * 6
    max_cll, max_fall, written = 0.0, 0.0, 0
    with raw.open("rb") as source, native_log.open("wb") as native_err, encode_log.open("wb") as encode_err:
        native = subprocess.Popen(stream, stdin=source, stdout=subprocess.PIPE, stderr=native_err)
        encoder = None
        try:
            encoder = subprocess.Popen(encode, stdin=subprocess.PIPE, stderr=encode_err)
            while True:
                data = native.stdout.read(frame_bytes)
                if not data:
                    break
                if len(data) != frame_bytes:
                    raise RuntimeError(f"{tag}: native emitted a partial frame ({len(data)} bytes)")
                codes = np.frombuffer(data, dtype="<u2").reshape(3, height, R.WIDTH) >> 6
                nits = R.PQ_NITS[codes.max(axis=0)]
                max_cll = max(max_cll, float(nits.max()))
                max_fall = max(max_fall, float(nits.mean()))
                encoder.stdin.write(data)
                written += 1
            encoder.stdin.close()
            native.stdout.close()
            native_code, encode_code = native.wait(), encoder.wait()
            if native_code or encode_code or written != frames:
                raise RuntimeError(f"{tag}: native exit {native_code}, encode exit {encode_code}, "
                                   f"frames {written}/{frames}; logs in {work}")
        finally:
            for process in (encoder, native):
                if process is not None and process.poll() is None:
                    process.terminate()
                    process.wait()
    proof_hash = None
    if detail_proof:
        expected = len(range(0, frames, 12)) * R.WIDTH * height * 3 * 4 * 2
        if dump.stat().st_size != expected:
            raise RuntimeError(f"{tag}: unexpected detail dump size")
        proof_hash = C.sha256(dump)
        dump.unlink()
    return {"look": look, "detail_multiplier": 1.0, "budget_factor": float(budget_factor), "amp_max": float(amp_max),
            "stream_command": stream, "encode_command": encode,
            "frames": written, "measured_light": [int(np.ceil(max_cll)), int(np.ceil(max_fall))],
            "source_and_preformation_sha256": proof_hash, "elapsed_seconds": time.monotonic() - started}


def verify_levels(work, entry, ffprobe):
    problems, records = [], {}
    for look in LOOKS:
        name = f"look_{look:.1f}.mp4"
        records[name] = C.probe_output(ffprobe, work / name, entry, problems)
    first = next(iter(records.values()))
    fields = ("width", "height", "r_frame_rate", "avg_frame_rate", "frame_count", "duration",
              "stream_start_time", "format_start_time", "first_pts", "first_pts_time")
    for name, record in records.items():
        for field in fields:
            if record[field] != first[field]:
                problems.append(f"{name}: {field} differs across levels")
    if problems:
        raise RuntimeError("HDR10/geometry verification failed: " + "; ".join(problems))
    return records


def render_shot(shot, args, stream_hash):
    started = time.monotonic()
    work = Path(tempfile.mkdtemp(prefix=f"{shot['shot_id']}-", dir=args.work_dir))
    detail_proof = shot["shot_id"] in args.proof_shots
    try:
        source, rate = source_info(shot, args.ffprobe)
        raw, height, frames, decode = C.decode_to_file(source, shot["start"], SECONDS, rate, work, hwaccel=True)
        source_hash = C.sha256(raw)
        levels = []
        for look in LOOKS:
            result = render_level(raw, height, frames, rate, look, work, detail_proof,
                                  args.budget_factor, args.amp_max)
            levels.append(result)
            print(json.dumps({"shot": shot["shot_id"], "look": look, "frames": frames,
                              "elapsed_seconds": round(result["elapsed_seconds"], 2),
                              "measured_light": result["measured_light"]}), flush=True)
        light = [max(level["measured_light"][i] for level in levels) for i in range(2)]
        if detail_proof and len({level["source_and_preformation_sha256"] for level in levels}) != 1:
            raise RuntimeError(f"{shot['shot_id']}: D/J output changed across look levels")
        for level in levels:
            tag = f"look_{level['look']:.1f}"
            level["mux_command"] = C.finish_side(work / f"{tag}.hevc", light, rate, work / f"{tag}.mp4")
        entry = {"width": R.WIDTH, "height": height, "fps": rate, "frames": frames, "light": light}
        verification = verify_levels(work, entry, args.ffprobe)
        proof = None
        if detail_proof:
            from slider_proof import measure
            proof = measure(work, raw, R.WIDTH, height, frames, rate, R.FFMPEG, str(args.observer))
        elapsed = time.monotonic() - started
        provenance = {"status": "hdr_verified", "shot": shot, "order": ORDER, "detail_multiplier": 1.0,
                      "budget_factor": args.budget_factor, "amp_max": args.amp_max,
                      "looks": list(LOOKS), "seconds": SECONDS, "source": source,
                      "stream": R.STREAM, "stream_sha256": stream_hash, "source_raw_sha256": source_hash,
                      "decode_command": decode, "levels": levels, "shared_light": light,
                      "geometry": entry, "files": verification, "proof": proof,
                      "detail_stage_identical": True if detail_proof else None,
                      "elapsed_seconds": elapsed, "completed_at": datetime.datetime.now().isoformat(timespec="seconds")}
        (work / "provenance.json").write_text(json.dumps(provenance, indent=1), encoding="utf-8")
        destination = args.output / shot["shot_id"]
        if destination.exists():
            raise FileExistsError(f"Refusing to overwrite {destination}")
        destination.mkdir()
        for path in [*(work / f"look_{look:.1f}.mp4" for look in LOOKS), work / "provenance.json"]:
            shutil.copy2(path, destination / path.name)
        if proof is not None:
            shutil.copy2(work / "proof.json", destination / "proof.json")
        for name, record in verification.items():
            if C.sha256(destination / name) != record["sha256"]:
                raise RuntimeError(f"Copy digest mismatch: {destination / name}")
        print(json.dumps({"shot": shot["shot_id"], "status": "hdr_verified", "elapsed_seconds": round(elapsed, 2),
                          "frames": frames, "fps": rate, "shared_light": light,
                          "detail_stage_identical": provenance["detail_stage_identical"]}), flush=True)
    except BaseException:
        print(f"Render stopped; local files retained in {work}", flush=True)
        raise
    shutil.rmtree(work)
    return provenance


def resume_shot(shot, args, stream_hash):
    directory = args.output / shot["shot_id"]
    record = json.loads((directory / "provenance.json").read_text())
    if (record.get("status") != "hdr_verified" or record.get("order") != ORDER or
            record.get("detail_multiplier") != 1.0 or record.get("looks") != list(LOOKS) or
            record.get("budget_factor") != args.budget_factor or record.get("amp_max") != args.amp_max or
            record.get("stream_sha256") != stream_hash):
        raise RuntimeError(f"Invalid provenance for resume: {directory}")
    for look in LOOKS:
        name = f"look_{look:.1f}.mp4"
        if C.sha256(directory / name) != record["files"][name]["sha256"]:
            raise RuntimeError(f"Invalid render digest for resume: {directory / name}")
    return record


def write_readme(output):
    command = ("& 'C:/Users/samha/AppData/Local/Programs/Python/Python313/python.exe' "
               f"'{ROOT.as_posix()}/tools/state_aware/slider_view.py' --condition=calib-ok")
    text = ("Slider session 1: seven D>J>V HDR10 look levels; fixed detail multiplier 1.0.\n"
            "1. Enable Windows HDR and run this PowerShell command:\n   " + command + "\n"
            "2. In the mpv window, press 1-7 or Left/Right to adjust the look while keeping playback position.\n"
            "   Each shot starts at a random level and loops. Wait for the session's verification.json before scoring.\n"
            "3. Press Enter or Space to accept and continue. q/Escape/closing aborts without a pick.\n"
            "   Picks append to G:/state-aware/director/slider.jsonl with condition and time spent; reruns resume.\n")
    (output / "README.txt").write_text(text, encoding="utf-8")
    return command


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("G:/state-aware/slider1"))
    parser.add_argument("--archive-existing", action="store_true")
    parser.add_argument("--archive", type=Path, default=Path("G:/state-aware/slider1_invalid"))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--stream", type=Path, default=STREAM)
    parser.add_argument("--observer", type=Path, default=ROOT / "cmake-build-director/bin/Release/observe_probe.exe")
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--ffprobe", default="ffprobe")
    parser.add_argument("--work-dir", type=Path, default=Path("C:/tmp/slider-render"))
    parser.add_argument("--proof-shots", nargs="*", default=["slider01", "slider02", "slider18"])
    parser.add_argument("--budget-factor", type=float, default=1.1)
    parser.add_argument("--amp-max", type=float, default=700.0)
    args = parser.parse_args()
    args.budget_factor, args.amp_max = C.validate_budget(args.budget_factor, args.amp_max)
    if args.archive_existing and args.resume:
        parser.error("archive-existing and resume are mutually exclusive")
    if args.work_dir.drive.upper() == "G:":
        parser.error("work-dir must be on the local disk")
    args.ffmpeg, args.ffprobe = executable(args.ffmpeg), executable(args.ffprobe)
    R.STREAM, R.FFMPEG = executable(args.stream), args.ffmpeg
    args.observer = Path(executable(args.observer))
    stream_hash = C.sha256(R.STREAM)
    shots_text = (args.output / "shots.json").read_text(encoding="utf-8")
    shots = json.loads(shots_text)
    if not shots or len({shot["shot_id"] for shot in shots}) != len(shots):
        raise ValueError("Expected distinct slider shots")
    if not set(args.proof_shots).issubset({shot["shot_id"] for shot in shots}):
        raise ValueError("Unknown proof shot")
    if args.archive_existing:
        if args.archive.exists():
            raise FileExistsError(f"Archive already exists; nothing moved: {args.archive}")
        args.output.rename(args.archive)
        args.output.mkdir()
        (args.output / "shots.json").write_text(shots_text, encoding="utf-8")
        print(f"Archived invalid session intact: {args.archive}", flush=True)
    elif not args.resume and any((args.output / shot["shot_id"]).exists() for shot in shots):
        raise FileExistsError("Existing renders require explicit archive-existing or validated resume")
    args.work_dir.mkdir(parents=True, exist_ok=True)
    launch = write_readme(args.output)
    began = datetime.datetime.now().isoformat(timespec="seconds")
    started = time.monotonic()
    completed = []
    for shot in shots:
        directory = args.output / shot["shot_id"]
        record = resume_shot(shot, args, stream_hash) if args.resume and directory.exists() else render_shot(shot, args, stream_hash)
        completed.append({"shot": shot["shot_id"], "status": record["status"], "elapsed_seconds": record["elapsed_seconds"],
                          "light": record["shared_light"], "detail_stage_identical": record["detail_stage_identical"]})
    report = {"status": "hdr_verified", "order": ORDER, "detail_multiplier": 1.0,
              "budget_factor": args.budget_factor, "amp_max": args.amp_max, "looks": list(LOOKS),
              "shot_count": len(completed), "file_count": len(completed) * len(LOOKS), "proof_shots": args.proof_shots,
              "started_at": began, "completed_at": datetime.datetime.now().isoformat(timespec="seconds"),
              "elapsed_seconds": time.monotonic() - started, "shots": completed,
              "provenance": "Each shot's provenance.json holds full commands, SHA256s, HDR10/geometry checks and proof.",
              "launch_command": launch}
    (args.output / "verification.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report), flush=True)
    print(launch, flush=True)


if __name__ == "__main__":
    main()
