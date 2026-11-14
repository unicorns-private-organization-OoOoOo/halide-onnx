"""Blind calibration A/B sets from an explicit plan, rendered serially through the render_ab HDR10 path.

python render_calib2.py --plan plan.json --output DIR --stream state_aware_stream.exe
                        [--order D>J>V|D>J>F] [--ffmpeg ffmpeg.exe] [--ffprobe ffprobe.exe] [--verify-only]
--order defaults to D>J>V (v4 formation, all fixes, ShotWhite); D>J>F renders v3."""
import argparse
import hashlib
import json
import random
import re
import shutil
import subprocess
import sys
import tempfile
from fractions import Fraction
from pathlib import Path

import numpy as np

import render_ab as R

ORDER = "D>J>V"
LABELS = ("A", "B")
PAIR_ID = re.compile(r"^[A-Za-z0-9_-]+$")
SOURCE_KEYS = ("path", "width", "height", "fps")
BUDGET_FACTOR_DEFAULT = 1.1
AMP_MAX_DEFAULT = 700.0


class Failure(RuntimeError):
    pass


def validate_budget(budget_factor, amp_max):
    """Numerical domain for the runtime budget controls (not a proof of other-control safety)."""
    with np.errstate(over="ignore", invalid="ignore"):
        factor32, amplitude32 = np.float32(budget_factor), np.float32(amp_max)
        scaled = factor32 * np.float32(203.0)
        spread = np.float32(5.0) * (amplitude32 - np.float32(203.0))
    if not (np.isfinite(factor32) and factor32 >= 1.0 and np.isfinite(scaled)):
        raise Failure(f"budget_factor {budget_factor!r} must be finite >= 1 with float32-scaled headroom finite")
    if not (np.isfinite(amplitude32) and amplitude32 >= 203.0 and np.isfinite(spread)):
        raise Failure(f"amp_max {amp_max!r} must be finite >= 203 with float32 5*(amp_max-203) finite")
    return float(budget_factor), float(amp_max)


def normalize_setting(pid, setting):
    """Required emult/look plus optional budget_factor/amp_max (defaults 1.1/700); canonical identity."""
    unknown = set(setting) - {"emult", "look", "budget_factor", "amp_max"}
    if unknown:
        raise Failure(f"{pid}: unknown setting keys {sorted(unknown)}")
    if not {"emult", "look"} <= set(setting):
        raise Failure(f"{pid}: settings must hold required emult and look")
    try:
        emult, look = float(setting["emult"]), float(setting["look"])
        budget_factor = float(setting.get("budget_factor", BUDGET_FACTOR_DEFAULT))
        amp_max = float(setting.get("amp_max", AMP_MAX_DEFAULT))
    except (TypeError, ValueError):
        raise Failure(f"{pid}: non-numeric setting {setting!r}")
    if not (np.isfinite(emult) and np.isfinite(look)):
        raise Failure(f"{pid}: emult and look must be finite")
    budget_factor, amp_max = validate_budget(budget_factor, amp_max)
    return {"emult": emult, "look": look, "budget_factor": budget_factor, "amp_max": amp_max}



def run_checked(command, what, **kwargs):
    result = subprocess.run(command, capture_output=True, **kwargs)
    if result.returncode:
        raise Failure(f"{what}: exit {result.returncode}: {result.stderr.decode(errors='replace').strip()[-2000:]}")
    return result.stdout


def tail(path):
    return Path(path).read_text(errors="replace").strip()[-2000:]


def load_plan(path):
    plan = json.loads(Path(path).read_text(encoding="utf-8"))
    seconds = float(plan["seconds"])
    if seconds <= 0:
        raise Failure("plan seconds must be positive")
    pairs, ids = plan["pairs"], set()
    if not pairs:
        raise Failure("plan has no pairs")
    for pair in pairs:
        pid = pair["id"]
        if not PAIR_ID.match(pid) or pid in ids:
            raise Failure(f"pair id {pid!r} is invalid or duplicated")
        ids.add(pid)
        missing = [k for k in SOURCE_KEYS if k not in pair["source"]]
        if missing:
            raise Failure(f"{pid}: source missing {missing}")
        if float(pair["start"]) < 0:
            raise Failure(f"{pid}: negative start")
        settings = [normalize_setting(pid, s) for s in pair["settings"]]
        if len(settings) != 2:
            raise Failure(f"{pid}: settings must be two entries")
        pair["settings"] = settings
    return int(plan["seed"]), seconds, pairs


def source_rate(ffprobe, source):
    out = json.loads(run_checked([ffprobe, "-v", "error", "-select_streams", "v:0", "-show_entries",
                                  "stream=r_frame_rate", "-of", "json", source["path"]], "probe source rate"))
    rate = Fraction(out["streams"][0]["r_frame_rate"])
    if rate <= 0 or abs(float(rate) - float(source["fps"])) > 1e-6:
        raise Failure(f"{source['path']}: probed rate {rate} disagrees with inventory fps {source['fps']}")
    return f"{rate.numerator}/{rate.denominator}"


def decode_to_file(source, start, seconds, rate, work, hwaccel=False):
    command, height = R.decode_command(source, start, seconds, hwaccel=hwaccel)
    frame_bytes = R.WIDTH * height * 6
    raw, err = work / "source.raw", work / "decode.err"
    with open(raw, "wb") as out, open(err, "wb") as log:
        code = subprocess.run(command, stdout=out, stderr=log).returncode
    if code:
        raise Failure(f"decode exit {code}: {tail(err)}")
    size = raw.stat().st_size
    frames, remainder = divmod(size, frame_bytes)
    if remainder or frames == 0:
        raise Failure(f"decode produced {size} bytes, not a whole number of {frame_bytes}-byte frames")
    expected = round(seconds * float(Fraction(rate)))
    if abs(frames - expected) > 1:
        raise Failure(f"decode produced {frames} frames, expected about {expected}")
    return raw, height, frames, command


def render_side(raw, height, frames, rate, setting, hevc, work, tag, *, white_log=None):
    frame_bytes = R.WIDTH * height * 6
    stream_cmd = [R.STREAM, str(R.WIDTH), str(height), ORDER, "1.6", "4", str(setting["emult"]),
                  str(setting["look"]), str(setting["amp_max"])]
    if white_log is not None:
        stream_cmd += ["ptw,taper,sky", "shot", str(white_log)]
    stream_cmd += ["--budget-factor", str(setting["budget_factor"])]
    encode_cmd = R.encode_command(height, rate, hevc)
    stream_err, encode_err = work / f"{tag}.stream.err", work / f"{tag}.encode.err"
    max_cll, max_fall, written = 0.0, 0.0, 0
    with open(raw, "rb") as source, open(stream_err, "wb") as serr, open(encode_err, "wb") as eerr:
        stream = subprocess.Popen(stream_cmd, stdin=source, stdout=subprocess.PIPE, stderr=serr)
        encode = subprocess.Popen(encode_cmd, stdin=subprocess.PIPE, stderr=eerr)
        try:
            while True:
                frame = stream.stdout.read(frame_bytes)
                if not frame:
                    break
                if len(frame) != frame_bytes:
                    raise Failure(f"{tag}: stream emitted partial frame of {len(frame)} bytes")
                codes = np.frombuffer(frame, "<u2").reshape(3, height, R.WIDTH) >> 6
                brightest = R.PQ_NITS[codes.max(axis=0)]
                max_cll = max(max_cll, float(brightest.max()))
                max_fall = max(max_fall, float(brightest.mean()))
                encode.stdin.write(frame)
                written += 1
        finally:
            encode.stdin.close()
            stream.stdout.close()
            stream_code, encode_code = stream.wait(), encode.wait()
    if stream_code:
        raise Failure(f"{tag}: stream exit {stream_code}: {tail(stream_err)}")
    if encode_code:
        raise Failure(f"{tag}: encode exit {encode_code}: {tail(encode_err)}")
    if written != frames:
        raise Failure(f"{tag}: stream emitted {written} frames for {frames} input frames")
    if not hevc.exists() or hevc.stat().st_size == 0:
        raise Failure(f"{tag}: encoder wrote no stream")
    return int(np.ceil(max_cll)), int(np.ceil(max_fall)), {"stream": stream_cmd, "encode": encode_cmd}


def finish_side(hevc, light, rate, mkv):
    hevc.write_bytes(R.insert_sei(hevc.read_bytes(), R.hdr10_sei(*light)))
    command = [R.FFMPEG, "-hide_banner", "-loglevel", "error", "-nostdin", "-y", "-r", rate, "-i", str(hevc),
               "-c", "copy", "-color_primaries", "bt2020", "-color_trc", "smpte2084", "-colorspace", "bt2020nc",
               "-color_range", "tv", str(mkv)]
    run_checked(command, f"mux {mkv.name}")
    hevc.unlink()
    return command


def render_pair(pair, labels, seconds, ffprobe, staging):
    pid, source, start = pair["id"], pair["source"], float(pair["start"])
    rate = source_rate(ffprobe, source)
    with tempfile.TemporaryDirectory(prefix=f"calib2_{pid}_") as tmp:
        work = Path(tmp)
        raw, height, frames, decode_cmd = decode_to_file(source, start, seconds, rate, work)
        sides = [s for i, s in enumerate(pair["settings"]) if s not in pair["settings"][:i]]
        measured, commands = [], {"decode": decode_cmd}
        for index, setting in enumerate(sides):
            cll, fall, cmds = render_side(raw, height, frames, rate, setting, work / f"side{index}.hevc", work,
                                          f"{pid}.side{index}")
            measured.append((cll, fall))
            commands[f"side{index}"] = cmds
        raw.unlink()
        light = (max(m[0] for m in measured), max(m[1] for m in measured))
        outputs = {}
        for index in range(len(sides)):
            mkv = staging / f"{pid}_side{index}.mkv"
            commands[f"side{index}"]["mux"] = finish_side(work / f"side{index}.hevc", light, rate, mkv)
            outputs[index] = mkv
    if len(sides) == 2:
        for label, setting in zip(labels, pair["settings"]):
            shutil.move(str(outputs[sides.index(setting)]), str(staging / f"{pid}_{label}.mkv"))
    else:
        shutil.move(str(outputs[0]), str(staging / f"{pid}_{labels[0]}.mkv"))
        shutil.copyfile(staging / f"{pid}_{labels[0]}.mkv", staging / f"{pid}_{labels[1]}.mkv")
    entry = {"source": source, "start": start, "seconds": seconds, "fps": rate, "width": R.WIDTH, "height": height,
             "frames": frames, "light": list(light), "control": len(sides) == 1, "order": ORDER,
             "commands": commands}
    entry.update({label: setting for label, setting in zip(labels, pair["settings"])})
    return entry


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 22):
            digest.update(chunk)
    return digest.hexdigest()


def side_data(frame, kind):
    return next((d for d in frame.get("side_data_list", []) if d.get("side_data_type") == kind), None)


def expected_mastering():
    q = lambda v: Fraction(int(round(v * 50000)), 50000)
    (rx, ry), (gx, gy), (bx, by) = R.MASTERING["primaries"]
    wx, wy = R.MASTERING["white"]
    values = {"red_x": rx, "red_y": ry, "green_x": gx, "green_y": gy, "blue_x": bx, "blue_y": by,
              "white_point_x": wx, "white_point_y": wy}
    out = {k: q(v) for k, v in values.items()}
    out["max_luminance"] = Fraction(int(round(R.MASTERING["max_nits"] * 10000)), 10000)
    out["min_luminance"] = Fraction(int(round(R.MASTERING["min_nits"] * 10000)), 10000)
    return out


def probe_output(ffprobe, path, entry, problems):
    command = [ffprobe, "-v", "error", "-select_streams", "v:0", "-show_streams", "-show_format", "-show_frames",
               "-of", "json", str(path)]
    data = json.loads(run_checked(command, f"probe {path.name}"))
    stream, frames = data["streams"][0], data.get("frames", [])
    name = path.name

    def expect(field, observed, wanted):
        if observed != wanted:
            problems.append(f"{name}: {field} {observed!r} != {wanted!r}")

    expect("codec", stream.get("codec_name"), "hevc")
    expect("profile", stream.get("profile"), "Main 10")
    expect("pix_fmt", stream.get("pix_fmt"), "yuv420p10le")
    expect("color_transfer", stream.get("color_transfer"), "smpte2084")
    expect("color_primaries", stream.get("color_primaries"), "bt2020")
    expect("color_space", stream.get("color_space"), "bt2020nc")
    expect("color_range", stream.get("color_range"), "tv")
    expect("width", stream.get("width"), entry["width"])
    expect("height", stream.get("height"), entry["height"])
    expect("r_frame_rate", Fraction(stream.get("r_frame_rate", "0/1")), Fraction(entry["fps"]))
    expect("avg_frame_rate", Fraction(stream.get("avg_frame_rate", "0/1")), Fraction(entry["fps"]))
    expect("frame_count", len(frames), entry["frames"])
    mastering_wanted = expected_mastering()
    light_wanted = tuple(entry["light"])
    key_frames = [i for i, f in enumerate(frames) if f.get("key_frame") == 1]
    if not frames or 0 not in key_frames:
        problems.append(f"{name}: first frame is not a key frame")
    checked = sorted(set([0] + key_frames)) if frames else []
    for index in checked:
        mastering = side_data(frames[index], "Mastering display metadata")
        light = side_data(frames[index], "Content light level metadata")
        if mastering is None or light is None:
            problems.append(f"{name}: frame {index} missing mastering or light SEI")
            continue
        for field, wanted in mastering_wanted.items():
            if Fraction(str(mastering.get(field, "-1"))) != wanted:
                problems.append(f"{name}: frame {index} {field} {mastering.get(field)} != {wanted}")
        observed_light = (int(light.get("max_content", -1)), int(light.get("max_average", -1)))
        if observed_light != light_wanted:
            problems.append(f"{name}: frame {index} light {observed_light} != {light_wanted}")
    first = frames[0] if frames else {}
    timing = [(f.get("pts_time"), f.get("duration_time", f.get("pkt_duration_time"))) for f in frames]
    return {"command": command, "sha256": sha256(path), "codec": stream.get("codec_name"),
            "profile": stream.get("profile"), "pix_fmt": stream.get("pix_fmt"),
            "color_transfer": stream.get("color_transfer"), "color_primaries": stream.get("color_primaries"),
            "color_space": stream.get("color_space"), "color_range": stream.get("color_range"),
            "width": stream.get("width"), "height": stream.get("height"),
            "r_frame_rate": stream.get("r_frame_rate"), "avg_frame_rate": stream.get("avg_frame_rate"),
            "frame_count": len(frames), "key_frames": key_frames, "sei_checked_frames": checked,
            "frame_timing_sha256": hashlib.sha256(json.dumps(timing, separators=(",", ":")).encode()).hexdigest(),
            "frame_timing_complete": bool(timing) and all(pts is not None for pts, duration in timing),
            "stream_start_time": stream.get("start_time"), "format_start_time": data["format"].get("start_time"),
            "duration": data["format"].get("duration"), "first_pts": first.get("pts"),
            "first_pts_time": first.get("pts_time"), "light": list(light_wanted)}


def verify(output, key, ffprobe):
    problems, files = [], {}
    pairs = {}
    for pid, entry in key.items():
        observed = {}
        for label in LABELS:
            path = output / f"{pid}_{label}.mkv"
            if not path.is_file():
                problems.append(f"{path.name}: missing")
                continue
            observed[label] = probe_output(ffprobe, path, entry, problems)
            files[path.name] = observed[label]
        if len(observed) == 2:
            a, b = observed["A"], observed["B"]
            for field in ("width", "height", "r_frame_rate", "frame_count", "duration", "stream_start_time",
                          "format_start_time", "first_pts", "first_pts_time"):
                if a[field] != b[field]:
                    problems.append(f"{pid}: {field} differs within pair")
            if entry["control"] and a["sha256"] != b["sha256"]:
                problems.append(f"{pid}: identical-settings files differ")
        pairs[pid] = sorted(observed)
    expected_names = {f"{pid}_{label}.mkv" for pid in key for label in LABELS}
    stray = sorted(p.name for p in output.glob("*.mkv") if p.name not in expected_names)
    problems += [f"{name}: unexpected file" for name in stray]
    return problems, files, pairs


def write_readme(output, ids):
    lines = ["Blind calibration pairs (HEVC Main10, PQ, BT.2020, HDR10).",
             "Compare <id>_A.mkv and <id>_B.mkv on an HDR display. Write one line per pair:",
             "  <id>: A / B / same [optional: detail, colour, skin, whites, blacks, brightness, artefacts]",
             "key.json holds the answers: open it only after scoring.", "", "Pairs:"]
    (output / "README.txt").write_text("\n".join(lines + [f"  {pid}:" for pid in ids]) + "\n", encoding="utf-8")


def main():
    global ORDER
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--stream", required=True)
    parser.add_argument("--order", default=ORDER, choices=("D>J>V", "D>J>F"))
    parser.add_argument("--ffmpeg", default=R.FFMPEG)
    parser.add_argument("--ffprobe")
    parser.add_argument("--verification")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    ffprobe = args.ffprobe or str(Path(args.ffmpeg).with_name("ffprobe.exe"))
    for tool in (args.stream, args.ffmpeg, ffprobe):
        if not Path(tool).is_file():
            raise Failure(f"executable not found: {tool}")
    R.FFMPEG, R.STREAM, ORDER = args.ffmpeg, args.stream, args.order
    seed, seconds, pairs = load_plan(args.plan)
    output = Path(args.output)
    key_path = output / "key.json"
    if args.verify_only:
        key = json.loads(key_path.read_text(encoding="utf-8"))["pairs"]
        if sorted(key) != sorted(p["id"] for p in pairs):
            raise Failure("key.json pairs do not match the plan")
        for pair in pairs:
            pid = pair["id"]
            recorded = [normalize_setting(pid, key[pid][label]) for label in LABELS]
            canonical = lambda setting: tuple(setting[name] for name in ("emult", "look", "budget_factor", "amp_max"))
            if sorted(map(canonical, recorded)) != sorted(map(canonical, pair["settings"])):
                raise Failure(f"{pid}: recorded settings do not match the plan")
    else:
        if output.exists() and any(output.iterdir()):
            raise Failure(f"{output} is not empty; refusing to mix with earlier output")
        rng = random.Random(seed)
        key = {}
        with tempfile.TemporaryDirectory(prefix="calib2_stage_") as tmp:
            staging = Path(tmp)
            for number, pair in enumerate(pairs, 1):
                labels = list(LABELS)
                rng.shuffle(labels)
                key[pair["id"]] = render_pair(pair, labels, seconds, ffprobe, staging)
                print(f"rendered {number}/{len(pairs)} {pair['id']}", flush=True)
            output.mkdir(parents=True, exist_ok=True)
            for pair in pairs:
                for label in LABELS:
                    shutil.copyfile(staging / f"{pair['id']}_{label}.mkv", output / f"{pair['id']}_{label}.mkv")
        key_path.write_text(json.dumps({"seed": seed, "plan": str(Path(args.plan).resolve()), "pairs": key},
                                       indent=1), encoding="utf-8")
        write_readme(output, [p["id"] for p in pairs])
    problems, files, observed_pairs = verify(output, key, ffprobe)
    report = {"status": "failed" if problems else "passed", "ffprobe": ffprobe, "ffmpeg": R.FFMPEG,
              "stream": R.STREAM, "problems": problems, "pairs": observed_pairs, "files": files}
    verification_path = Path(args.verification) if args.verification else output / "verification.json"
    verification_path.parent.mkdir(parents=True, exist_ok=True)
    verification_path.write_text(json.dumps(report, indent=1), encoding="utf-8")
    if problems:
        print(f"verification FAILED: {len(problems)} problem(s), see {verification_path}", file=sys.stderr)
        for problem in problems:
            print(" ", problem, file=sys.stderr)
        sys.exit(1)
    print(f"verification passed: {len(files)} files in {len(key)} pairs", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Failure as error:
        print(f"FAILED: {error}", file=sys.stderr)
        sys.exit(1)
