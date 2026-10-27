"""Fixed-look counterfactual feature table for calibration pairs (calib, calib2, calib3, calib4, v4review2).

Every pair window is measured at detail multiplier 1 with looks 1.1, 1.25 and 1.5, independent of the settings
that were actually rendered; A/B setting mappings stay in each round's key.json and never enter this table.
--order selects the formation: D>J>V (v4, current-frame white, all fixes; default) or D>J>F (v3).
Run: python calib_features.py --root G:/state-aware --rounds calib calib2 calib3 calib4 --output DIR --native EXE
     --model ONNX --ffmpeg EXE [--ffprobe EXE] [--sample-every 12] [--order D>J>V|D>J>F]"""
import argparse
import csv
import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

import render_ab as R

LOOKS = (1.1, 1.25, 1.5)
FIELDS = ("edge_gain", "dark_edge_fraction", "outside_709", "outside_p3", "apl_ratio", "above_600",
          "peak_luma_sampled", "source_chroma_mean", "output_chroma_mean", "chroma_ratio",
          "source_chromatic_fraction", "neutralized_fraction", "output_chroma_rms")
FACE_FIELDS = ("face_fraction", "face_count", "largest_face_fraction")
CSV_FIELDS = ("outside_709", "outside_p3", "apl_ratio", "above_600", "edge_gain", "dark_edge_fraction",
              "source_chroma_mean", "output_chroma_mean", "chroma_ratio", "output_chroma_rms",
              "neutralized_fraction", "source_chromatic_fraction")
DETECTOR = {"input_size": [640, 640], "score_threshold": 0.6, "nms_threshold": 0.3, "top_k": 5000,
            "input": "gbrp16le/65280 clamp, floor(x*255+0.5) BGR8, cv2.resize 640x640 INTER_LINEAR (stretch)",
            "boxes": "x,y,w,h scaled independently by W/640 and H/640, clipped to frame",
            "backend": "OpenCV CPU default"}
CONVENTION = ("fixed-look counterfactual: every window measured at detail multiplier 1 with looks 1.1, 1.25 and 1.5 "
              "regardless of the settings rendered for review")
LEGACY_SECONDS = 6.0


class Failure(Exception):
    pass


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def run(command, what):
    result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if result.returncode != 0:
        raise Failure(f"{what} failed ({result.returncode}): {result.stderr.decode(errors='replace')[-2000:]}")
    return result.stdout


def atomic_write(path, text):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def load_pairs(root, rounds, inventory, train):
    by_path = {str(Path(s["path"])).lower(): s for s in inventory["sources"]}
    pairs = []
    for round_name in rounds:
        key_path = root / round_name / "key.json"
        key = json.loads(key_path.read_text(encoding="utf-8"))
        if "pairs" in key:
            for pid, entry in key["pairs"].items():
                source = entry["source"]
                known = by_path.get(str(Path(source["path"])).lower())
                if known is None:
                    raise Failure(f"{round_name}/{pid}: source {source['path']} not in inventory")
                title = source.get("title", known["title"])
                role = source.get("role", known.get("role"))
                pairs.append({"uid": f"{round_name}/{pid}", "round": round_name, "id": pid, "key": str(key_path),
                              "title": title, "role": role, "source": source, "start": float(entry["start"]),
                              "seconds": float(entry["seconds"]), "a_file": root / round_name / f"{pid}_A.mkv"})
        else:
            for pid, entry in key.items():
                ref = entry["source"]
                source = next(s for s in inventory["sources"]
                              if s["title"] == ref["title"] and ref["part"] in Path(s["path"]).name)
                pairs.append({"uid": f"{round_name}/{pid}", "round": round_name, "id": pid, "key": str(key_path),
                              "title": source["title"], "role": source.get("role"), "source": source,
                              "start": float(ref["start"]), "seconds": LEGACY_SECONDS,
                              "a_file": root / round_name / f"{pid}_A.mkv"})
    for pair in pairs:
        if pair["title"] not in train:
            raise Failure(f"{pair['uid']}: title {pair['title']} is not in the train split")
        if pair["role"] != "sdr":
            raise Failure(f"{pair['uid']}: source role {pair['role']} is not sdr")
    if len({p["uid"] for p in pairs}) != len(pairs):
        raise Failure("duplicate pair uid")
    return pairs


def probe_geometry(ffprobe, pair, height):
    if not pair["a_file"].exists():
        raise Failure(f"{pair['uid']}: review file {pair['a_file']} missing for geometry probe")
    out = json.loads(run([ffprobe, "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "stream=width,height", "-of", "json", str(pair["a_file"])], "ffprobe"))
    stream = out["streams"][0]
    if (stream["width"], stream["height"]) != (R.WIDTH, height):
        raise Failure(f"{pair['uid']}: review geometry {stream['width']}x{stream['height']} "
                      f"disagrees with source window {R.WIDTH}x{height}")


def window_signature(pair, config):
    source = pair["source"]
    stat = os.stat(source["path"])
    identity = {"path": str(Path(source["path"]).resolve()), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns,
                "source_width": source["width"], "source_height": source["height"],
                "crop": list(R.geometry(source)[:4]), "start": round(pair["start"], 6),
                "seconds": round(pair["seconds"], 6), "width": R.WIDTH, "config": config}
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest(), identity


def decode_window(pair, stride, work):
    command, height = R.decode_command(pair["source"], pair["start"], pair["seconds"])
    vf = command.index("-vf") + 1
    command[vf] = f"select='not(mod(n\\,{stride}))'," + command[vf]
    raw, err = work / "window.gbr16", work / "decode.err"
    with open(raw, "wb") as out, open(err, "wb") as errs:
        code = subprocess.run(command, stdout=out, stderr=errs).returncode
    if code != 0:
        raise Failure(f"{pair['uid']}: decode failed ({code}): {err.read_text(errors='replace')[-2000:]}")
    frame_bytes = R.WIDTH * height * 3 * 2
    size = raw.stat().st_size
    if size == 0 or size % frame_bytes:
        raise Failure(f"{pair['uid']}: decoded {size} bytes, not a positive multiple of {frame_bytes}")
    return raw, height, size // frame_bytes, command


def native_readings(native, order, raw, height, frames, uid, work):
    out = work / "native.jsonl"
    run([native, str(R.WIDTH), str(height), str(raw), str(out), order], f"{uid}: native helper")
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(rows) != len(LOOKS) * frames:
        raise Failure(f"{uid}: native wrote {len(rows)} rows for {frames} samples at {len(LOOKS)} looks")
    readings, labels = {}, {float(np.float32(look)): look for look in LOOKS}
    for row in rows:
        key = (int(row["frame"]), labels.get(float(np.float32(row["look"]))))
        if key[1] is None or key in readings or not 0 <= key[0] < frames:
            raise Failure(f"{uid}: unexpected native row frame={row['frame']} look={row['look']}")
        for field in FIELDS:
            value = row.get(field, "missing")
            if value == "missing" or (value is not None and not math.isfinite(float(value))):
                raise Failure(f"{uid}: native field {field} invalid at frame {key[0]} look {key[1]}")
        readings[key] = {field: (None if row[field] is None else float(row[field])) for field in FIELDS}
    return readings


def union_area(boxes):
    xs = sorted({b[0] for b in boxes} | {b[2] for b in boxes})
    area = 0.0
    for x0, x1 in zip(xs, xs[1:]):
        spans = sorted((b[1], b[3]) for b in boxes if b[0] <= x0 and b[2] >= x1)
        covered, top, bottom = 0.0, None, None
        for y0, y1 in spans:
            if bottom is None or y0 > bottom:
                if bottom is not None:
                    covered += bottom - top
                top, bottom = y0, y1
            else:
                bottom = max(bottom, y1)
        if bottom is not None:
            covered += bottom - top
        area += covered * (x1 - x0)
    return area


def detect_faces(detector, raw, height, index):
    plane = R.WIDTH * height
    data = np.fromfile(raw, dtype="<u2", count=3 * plane, offset=index * 3 * plane * 2).reshape(3, height, R.WIDTH)
    g, b, r = (np.floor(np.clip(p.astype(np.float64) / 65280.0, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
               for p in data)
    image = cv2.resize(np.dstack((b, g, r)), (640, 640), interpolation=cv2.INTER_LINEAR)
    _, faces = detector.detect(image)
    sx, sy = R.WIDTH / 640.0, height / 640.0
    boxes, scores = [], []
    for face in ([] if faces is None else faces):
        x0, y0 = min(max(face[0] * sx, 0.0), R.WIDTH), min(max(face[1] * sy, 0.0), height)
        x1 = min(max((face[0] + face[2]) * sx, 0.0), R.WIDTH)
        y1 = min(max((face[1] + face[3]) * sy, 0.0), height)
        boxes.append([float(x0), float(y0), float(x1), float(y1)])
        scores.append(float(face[14]))
    total = float(R.WIDTH * height)
    positive = [b for b in boxes if b[2] > b[0] and b[3] > b[1]]
    return {"face_fraction": union_area(positive) / total if positive else 0.0, "face_count": len(boxes),
            "largest_face_fraction": max(((b[2] - b[0]) * (b[3] - b[1]) for b in boxes), default=0.0) / total,
            "boxes_xyxy": boxes, "scores": scores}


def aggregate(values):
    valid = np.array([v for v in values if v is not None], dtype=np.float64)
    if valid.size == 0:
        return {"mean": None, "p50": None, "p95": None, "min": None, "max": None, "valid_count": 0}
    return {"mean": float(valid.mean()), "p50": float(np.percentile(valid, 50)),
            "p95": float(np.percentile(valid, 95)), "min": float(valid.min()), "max": float(valid.max()),
            "valid_count": int(valid.size)}


def measure_window(pair, signature, identity, args, detector, path):
    with tempfile.TemporaryDirectory(prefix="calib_features_") as tmp:
        work = Path(tmp)
        raw, height, frames, command = decode_window(pair, args.sample_every, work)
        readings = native_readings(args.native, args.order, raw, height, frames, pair["uid"], work)
        samples = []
        for index in range(frames):
            samples.append({"sample": index, "source_frame": index * args.sample_every,
                            "looks": {str(look): readings[(index, look)] for look in LOOKS},
                            "faces": detect_faces(detector, raw, height, index)})
    record = {"signature": signature, "identity": identity, "height": height, "samples_count": frames,
              "decode_command": command, "convention": CONVENTION, "samples": samples,
              "aggregate": {"looks": {str(look): {f: aggregate([s["looks"][str(look)][f] for s in samples])
                                                  for f in FIELDS} for look in LOOKS},
                            "faces": {f: aggregate([s["faces"][f] for s in samples]) for f in FACE_FIELDS}}}
    atomic_write(path, json.dumps(record, indent=1))
    return record


def csv_row(row, record):
    out = {"pair_uid": row["pair_uid"], "round": row["round"], "id": row["id"], "title": row["title"],
           "start": row["start"], "seconds": row["seconds"], "window": row["window"],
           "samples": record["samples_count"]}
    for look in LOOKS:
        for field in CSV_FIELDS:
            stats = record["aggregate"]["looks"][str(look)][field]
            for stat in ("mean", "p95"):
                out[f"{field}_{look}_{stat}"] = "" if stats[stat] is None else stats[stat]
            out[f"{field}_{look}_valid"] = stats["valid_count"]
    for field in FACE_FIELDS:
        stats = record["aggregate"]["faces"][field]
        for stat in ("mean", "p95", "max"):
            out[f"{field}_{stat}"] = "" if stats[stat] is None else stats[stat]
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--rounds", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--native", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--ffmpeg", required=True)
    parser.add_argument("--ffprobe")
    parser.add_argument("--sample-every", type=int, default=12)
    parser.add_argument("--order", default="D>J>V", choices=("D>J>V", "D>J>F"))
    args = parser.parse_args()
    if args.sample_every < 1:
        raise Failure("--sample-every must be positive")
    R.FFMPEG = args.ffmpeg
    root, output = Path(args.root).resolve(), Path(args.output).resolve()
    for round_name in args.rounds:
        if output == (root / round_name) or (root / round_name) in output.parents:
            raise Failure(f"{output} lies inside reviewer folder {root / round_name}")
    inventory = json.loads((root / "inventory-v2.json").read_text(encoding="utf-8"))
    train = set(json.loads((Path(__file__).parent / "split.json").read_text(encoding="utf-8"))["train"])
    pairs = load_pairs(root, args.rounds, inventory, train)

    ffmpeg_version = run([args.ffmpeg, "-version"], "ffmpeg -version").decode(errors="replace").splitlines()[0]
    config = {"native": str(Path(args.native).resolve()), "native_sha256": sha256(args.native),
              "model_sha256": sha256(args.model), "cv2": cv2.__version__, "detector": DETECTOR,
              "ffmpeg": str(Path(args.ffmpeg).resolve()), "ffmpeg_version": ffmpeg_version,
              "sample_every": args.sample_every, "looks": list(LOOKS), "detail_mult": 1.0,
              "source_scale": 65280, "order": args.order}
    windows_dir = output / "windows"
    windows_dir.mkdir(parents=True, exist_ok=True)
    detector = cv2.FaceDetectorYN.create(args.model, "", (640, 640), 0.6, 0.3, 5000)

    records, rows, window_files = {}, [], {}
    for number, pair in enumerate(pairs, 1):
        signature, identity = window_signature(pair, config)
        if args.ffprobe:
            probe_geometry(args.ffprobe, pair, R.geometry(pair["source"])[4])
        path = windows_dir / f"{signature[:20]}.json"
        if signature not in records:
            cached = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
            if cached is not None and cached.get("signature") == signature:
                records[signature] = cached
                state = "cached"
            else:
                records[signature] = measure_window(pair, signature, identity, args, detector, path)
                state = "measured"
        else:
            state = "shared"
        window_files[pair["uid"]] = str(path)
        rows.append({"pair_uid": pair["uid"], "round": pair["round"], "id": pair["id"], "key": pair["key"],
                     "title": pair["title"], "source_path": pair["source"]["path"],
                     "crop": list(R.geometry(pair["source"])[:4]), "start": pair["start"],
                     "seconds": pair["seconds"], "window": path.name, "window_signature": signature,
                     "samples": records[signature]["samples_count"],
                     "looks": records[signature]["aggregate"]["looks"],
                     "faces": records[signature]["aggregate"]["faces"]})
        print(f"{number}/{len(pairs)} {pair['uid']} {state}", flush=True)

    atomic_write(output / "features.jsonl", "".join(json.dumps(r) + "\n" for r in rows))
    flat = [csv_row(r, records[r["window_signature"]]) for r in rows]
    tmp = output / "features.csv.tmp"
    with open(tmp, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(flat[0]))
        writer.writeheader()
        writer.writerows(flat)
    os.replace(tmp, output / "features.csv")
    samples = sum(r["samples_count"] for r in records.values())
    manifest = {"convention": CONVENTION, "config": config, "model": str(Path(args.model).resolve()),
                "ffprobe": args.ffprobe, "rounds": args.rounds, "pair_uids": [r["pair_uid"] for r in rows],
                "window_files": window_files, "pair_count": len(rows), "unique_window_count": len(records),
                "sample_count": samples}
    atomic_write(output / "manifest.json", json.dumps(manifest, indent=1))
    print(f"pairs={len(rows)} unique_windows={len(records)} samples={samples} "
          f"native={config['native']} faces=opencv-cpu cv2={cv2.__version__}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except (Failure, StopIteration, KeyError, OSError) as error:
        print(f"calib_features: {type(error).__name__}: {error}", file=sys.stderr)
        sys.exit(1)
