"""Register only the six supplied brightness2 films and bind deterministic source windows."""
import argparse
import hashlib
import json
import subprocess
from fractions import Fraction
from pathlib import Path

import numpy as np
import audit_brightness_loupe as A
import ingest_films as I

ROOT = Path(__file__).resolve().parents[2]
PROTOCOL = ROOT / "docs/research/brightness2-validation-protocol.json"
PROTOCOL_SHA = "a951ff5b7ce0b61b5bf04add3e1bcb105e61f89e101384a017e78ab487db50af"


def rank(domain, identity, seed=202611092):
    raw = json.dumps([seed, domain, identity], ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest(), json.dumps(identity, ensure_ascii=False, separators=(",", ":"))


def json_command(command):
    result = subprocess.run(command, capture_output=True, text=True, check=True, timeout=180)
    return json.loads(result.stdout)


def frame_times(ffmpeg, source, start, directory):
    output = directory / "timing.txt"
    log = directory / "timing.err"
    command = [ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-ss", f"{start:.3f}",
               "-copyts", "-i", source["path"], "-map", "0:v:0", "-an", "-sn", "-frames:v", "144",
               "-fps_mode", "passthrough", "-vf", "scale=16:16,format=gray", "-c:v", "rawvideo",
               "-f", "framemd5", "-hash", "sha256", "pipe:1"]
    with output.open("wb") as out, log.open("wb") as err:
        result = subprocess.run(command, stdout=out, stderr=err, timeout=180)
    if result.returncode:
        raise ValueError(log.read_text(errors="replace")[-2000:])
    lines = output.read_text().splitlines()
    time_base = next(Fraction(line.split(":", 1)[1].strip()) for line in lines if line.startswith("#tb 0:"))
    rows = [[x.strip() for x in line.split(",")] for line in lines if line and not line.startswith("#")]
    if len(rows) != 144:
        raise ValueError("source timing decode did not produce exactly 144 frames")
    pts = [int(row[2]) * time_base for row in rows]
    duration = [int(row[3]) * time_base for row in rows]
    rate = Fraction(source["rate"])
    if any(b - a != 1 / rate for a, b in zip(pts, pts[1:])) or any(d != 1 / rate for d in duration):
        raise ValueError("source window is not exact constant-rate presentation")
    return {"command": command, "time_base": str(time_base), "pts": [str(t) for t in pts],
            "durations": [str(t) for t in duration], "frame_count": 144,
            "first_seconds": float(pts[0]), "end_seconds": float(pts[-1] + duration[-1]), "timing_evidence_sha256": A.sha(output)}


def crop_window(ffmpeg, source, start):
    w, h = source["width"], source["height"]
    sw, sh = 480, max(2, round(480 * h / w / 2) * 2)
    command = [ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-ss", f"{start + 1:.3f}",
               "-i", source["path"], "-map", "0:v:0", "-an", "-sn", "-frames:v", "3",
               "-vf", f"scale={sw}:{sh}:flags=bilinear,format=gray", "-f", "rawvideo", "pipe:1"]
    result = subprocess.run(command, capture_output=True, check=True, timeout=180)
    if len(result.stdout) != 3 * sw * sh:
        raise ValueError("source crop probe did not decode three frames")
    frame = np.frombuffer(result.stdout[:sw * sh], np.uint8).reshape(sh, sw).astype(float)
    rm, cm = frame.mean(axis=1), frame.mean(axis=0)
    top, bot = int(np.argmax(rm > 12)), int(sh - np.argmax(rm[::-1] > 12))
    left, right = int(np.argmax(cm > 12)), int(sw - np.argmax(cm[::-1] > 12))
    fallback = bot - top < sh * .5 or right - left < sw * .5
    if fallback:
        crop = list(source["crop"])
    else:
        cw, ch = round(w * (right - left) / sw / 2) * 2, round(h * (bot - top) / sh / 2) * 2
        cx, cy = round(w * left / sw / 2) * 2, round(h * top / sh / 2) * 2
        crop = [cw, ch, min(max(cx, 0), w - cw), min(max(cy, 0), h - ch)]
    cw, ch, cx, cy = crop
    if cw <= 0 or ch <= 0 or cx < 0 or cy < 0 or cx + cw > w or cy + ch > h or any(v % 2 for v in crop):
        raise ValueError("invalid refined source crop")
    return crop, {"command": command, "existing_threshold_rule": "sample_film_shots.detect_crop", "used_full_ingest_crop": fallback,
                  "decoded_probe_sha256": hashlib.sha256(result.stdout).hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=ROOT / "cmake-build-director/brightness2-validation")
    parser.add_argument("--ffmpeg", required=True)
    parser.add_argument("--ffprobe", required=True)
    args = parser.parse_args()
    work = args.work.resolve()
    if A.sha(PROTOCOL) != PROTOCOL_SHA:
        raise ValueError("locked protocol changed")
    protocol = A.load(PROTOCOL)
    intake = A.load(ROOT / "cmake-build-director/brightness2-validation-plan/source-intake.json")
    amendment = A.load(work / "source-colour-amendment.json")
    amended = {s["path"] for s in amendment["sources"]}
    pins = {"protocol": PROTOCOL_SHA, "amendment": A.sha(work / "source-colour-amendment.json"),
            "code": A.sha(__file__), "ingest": A.sha(I.__file__), "ffmpeg": A.sha(args.ffmpeg), "ffprobe": A.sha(args.ffprobe)}
    state_path = work / "sources.json"
    state = A.load(state_path) if state_path.exists() else {"schema": 1, "pins": pins, "sources": []}
    if state["pins"] != pins:
        raise ValueError("source checkpoint code/tool/protocol mismatch")
    for source in intake["sources"]:
        path = Path(source["path"])
        stat = path.stat()
        prior = next((s for s in state["sources"] if s["path"] == source["path"]), None)
        if prior:
            if (stat.st_size, stat.st_mtime_ns) != (prior["size_bytes"], prior["mtime_ns"]):
                raise ValueError("registered source changed; refusing checkpoint reuse")
            continue
        probe_command = [args.ffprobe, "-v", "error", "-select_streams", "v:0", "-show_streams", "-show_format", "-of", "json", str(path)]
        probed = json_command(probe_command)
        stream = probed["streams"][0]
        rate = Fraction(stream["r_frame_rate"])
        if rate not in (Fraction(24000, 1001), Fraction(24)) or Fraction(stream["avg_frame_rate"]) != rate or stream["width"] < 1920:
            raise ValueError(f"{source['title']}: unsupported rate or resolution")
        for field, expected in (("color_space", "bt709"), ("color_transfer", "bt709"), ("color_primaries", "bt709"), ("color_range", "tv")):
            observed = stream.get(field)
            if observed not in (None, "unknown", expected):
                raise ValueError(f"{source['title']}: contradictory {field}={observed}")
            if observed != expected and source["path"] not in amended:
                raise ValueError("missing colour metadata without explicit interpretation authorization")
        if source["title_group"] in protocol["exposure"]["excluded_canonical_groups"]:
            raise ValueError("source title was excluded")
        print(f"HASHING {source['title']}", flush=True)
        digest = A.sha(path)
        print(f"INGESTING {source['title']}", flush=True)
        meta = {"pix_fmt": stream["pix_fmt"], "width": stream["width"], "height": stream["height"],
                "fps": float(rate), "duration": float(probed["format"]["duration"]),
                "v_duration": float(stream.get("duration") or 0),
                "v_nb_frames": stream.get("nb_frames") or stream.get("tags", {}).get("NUMBER_OF_FRAMES")}
        ingested = I.ingest(args.ffmpeg, str(path), meta)
        endstat = path.stat()
        if (endstat.st_size, endstat.st_mtime_ns) != (stat.st_size, stat.st_mtime_ns):
            raise ValueError("source changed during full hashing/ingestion")
        record = {**source, **meta, **ingested, "rate": f"{rate.numerator}/{rate.denominator}",
                  "sha256": digest, "size_bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns,
                  "probe_command": probe_command, "probe": probed,
                  "colour_interpretation": "explicit_user_authorized_SDR_BT709_limited" if str(path).replace('\\', '/') in amended else "stream_signals_SDR_BT709_limited"}
        state["sources"].append(record)
        A.atomic_json(state_path, state)
        print(f"REGISTERED {source['title']}: {record['frames']} frames, {len(record['cuts'])} cuts", flush=True)
    if len(state["sources"]) != 6:
        raise ValueError("six sources required")
    pools, shots, failures = [], [], []
    for source in sorted(state["sources"], key=lambda s: rank("titles", s["title_group"])):
        low, high = source["content_start"] + 300, source["content_end"] - 600
        cuts = sorted(set([source["content_start"], *source["cuts"], source["content_end"]]))
        segments = []
        for begin, end in zip(cuts, cuts[1:]):
            if begin < low or end > high or end - begin < 6.5:
                continue
            identity = [source["title_group"], source["sha256"], f"{begin:.3f}", f"{end:.3f}"]
            segments.append({"begin": begin, "end": end, "start": round(begin + .25, 3), "identity": identity, "rank": rank("segments", identity)[0]})
        segments.sort(key=lambda s: (s["rank"], s["identity"]))
        eligible_pairs = [(i, j) for i in range(len(segments)) for j in range(i + 1, len(segments)) if abs(segments[i]["start"] - segments[j]["start"]) >= 600]
        if not eligible_pairs:
            raise ValueError(f"{source['title']}: no separated shot pair")
        selected = None
        checked = {}
        for i, j in eligible_pairs:
            successful = True
            for index in (i, j):
                if index in checked:
                    successful &= checked[index] is not None
                    continue
                seg = segments[index]
                directory = work / "source-qc" / source["title_group"] / str(index)
                directory.mkdir(parents=True, exist_ok=True)
                try:
                    timing = frame_times(args.ffmpeg, source, seg["start"], directory)
                    tolerance = 1 / float(Fraction(source["rate"])) + .001
                    if timing["first_seconds"] < seg["start"] - .001 or timing["first_seconds"] > seg["start"] + tolerance or timing["end_seconds"] > seg["end"] - .25 + .001:
                        raise ValueError("144-frame source timing crosses declared cut margins")
                    crop, crop_proof = crop_window(args.ffmpeg, source, seg["start"])
                    checked[index] = {"segment_identity": seg["identity"], "segment_rank": seg["rank"],
                        "source": {"title": source["title"], "title_group": source["title_group"], "family": source["title_group"],
                        "path": source["path"], "source_sha256": source["sha256"], "source_size": source["size_bytes"],
                        "source_mtime_ns": source["mtime_ns"], "width": source["width"], "height": source["height"],
                        "pix_fmt": source["pix_fmt"], "fps": source["fps"], "rate": source["rate"],
                        "start": seg["start"], "seconds": 6.0, "frames": 144, "crop": crop,
                        "shot_end": seg["end"], "colour_interpretation": source["colour_interpretation"]},
                        "source_timing": timing, "crop_proof": crop_proof}
                except (ValueError, subprocess.SubprocessError) as error:
                    checked[index] = None
                    failures.append({"title": source["title"], "segment": seg, "technical_reason": str(error)})
                    successful = False
            if successful:
                selected = [i, j]
                shots.extend(checked[k] for k in selected)
                break
        if selected is None:
            raise ValueError(f"{source['title']}: all separated pairs failed technical checks")
        pools.append({"title_group": source["title_group"], "source_sha256": source["sha256"], "segments": segments,
                      "valid_pair_rank_positions": eligible_pairs, "selected_rank_positions": selected})
    shots.sort(key=lambda s: rank("review-shots", s["segment_identity"]))
    for index, shot in enumerate(shots, 1):
        shot["id"] = f"v{index:02d}"
        shot["source"]["shot_id"] = shot["id"]
    cohort = {"schema": 1, "experiment": protocol["experiment"], "protocol_sha256": PROTOCOL_SHA,
              "amendment_sha256": pins["amendment"], "sources_sha256": A.sha(state_path),
              "source_pins": pins, "pools": pools, "technical_replacements": failures, "shots": shots}
    cohort_path = work / "cohort.json"
    if cohort_path.exists() and A.load(cohort_path) != cohort:
        raise ValueError("existing cohort differs; refusing replacement")
    A.atomic_json(cohort_path, cohort)
    print(f"COHORT BOUND: {len(shots)} shots, {len(pools)} new titles, {len(failures)} technical exclusions", flush=True)


if __name__ == "__main__":
    main()
