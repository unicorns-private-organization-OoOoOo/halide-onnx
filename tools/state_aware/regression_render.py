"""Render the approved 30-shot GPU skin-LOOK ablation and prepare a blinded HDR review."""
import argparse
import json
import os
import random
import shutil
import subprocess
from pathlib import Path

import loupe_meters as LM
import regression_set as R


def atomic_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2), encoding="utf-8")
    temporary.replace(path)


def checked(command, log):
    with log.open("wb") as f:
        subprocess.run(command, stdout=f, stderr=subprocess.STDOUT, check=True, timeout=1200,
                       creationflags=subprocess.BELOW_NORMAL_PRIORITY_CLASS if os.name == "nt" else 0)


def inspect(ffprobe, path):
    p = subprocess.run([ffprobe, "-v", "error", "-select_streams", "v:0", "-count_frames",
                        "-show_streams", "-show_format", "-of", "json", str(path)],
                       capture_output=True, text=True, check=True, timeout=120)
    result = json.loads(p.stdout)
    stream = result["streams"][0]
    if (stream.get("color_transfer") != "smpte2084" or stream.get("color_primaries") != "bt2020" or
            stream.get("color_space") != "bt2020nc" or "10" not in stream.get("pix_fmt", "")):
        raise RuntimeError(f"render is not 10-bit BT.2020/PQ: {path}")
    if stream["width"] != 1920 or int(stream.get("nb_read_frames", "0")) <= 132:
        raise RuntimeError(f"render does not cover the frozen metric frame window: {path}")
    return result


def render(args, manifest, manifest_hash):
    renderer = R.ROOT / manifest["renderer"]["path"]
    if R.digest(renderer) != manifest["renderer"]["sha256"]:
        raise RuntimeError("renderer changed after the study was frozen")
    selected = [c for c in manifest["clips"] if not args.clip or c["key"] == args.clip]
    if not selected:
        raise ValueError(f"clip not in frozen manifest: {args.clip}")
    count = 0
    for clip in selected:
        source = Path(clip["record"]["source"]["path"])
        stat = source.stat()
        if [stat.st_size, stat.st_mtime_ns] != clip["source_stat"]:
            raise RuntimeError(f"source metadata changed: {source}")
        for side, values in manifest["sides"].items():
            folder = R.media(manifest, side)
            folder.mkdir(parents=True, exist_ok=True)
            dest = folder / f"{clip['key']}.mp4"
            if dest.exists() and dest.with_suffix(".json").exists():
                R.provenance(dest, clip["key"], side, manifest_hash)
                continue
            partial = folder / f"{clip['key']}.partial.mkv"
            partial_mp4 = folder / f"{clip['key']}.partial.mp4"
            src = clip["record"]["source"]
            command = [str(renderer), "--input", str(source), "--output", str(partial),
                       "--start", str(src["start"]), "--seconds", str(manifest["review_seconds"]),
                       "--crop", ":".join(map(str, src["crop"])), "--face-detect"]
            for key, value in {**manifest["common_options"], **values}.items():
                command += [f"--{key}", str(value)]
            log = folder / f"{clip['key']}.render.log"
            checked(command, log)
            probe = inspect(args.ffprobe, partial)
            mux = [args.ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
                   "-i", str(partial), "-map", "0:v:0", "-c", "copy", "-tag:v", "hvc1",
                   "-movflags", "+faststart", str(partial_mp4)]
            checked(mux, folder / f"{clip['key']}.mux.log")
            final_probe = inspect(args.ffprobe, partial_mp4)
            if final_probe["streams"][0]["nb_read_frames"] != probe["streams"][0]["nb_read_frames"]:
                raise RuntimeError("frame count changed while remuxing")
            partial_mp4.replace(dest)
            receipt = {"key": clip["key"], "side": side, "manifest_sha256": manifest_hash,
                       "renderer_sha256": manifest["renderer"]["sha256"], "video_sha256": R.digest(dest),
                       "command": command, "mux_command": mux, "probe": final_probe,
                       "source_stat": clip["source_stat"]}
            atomic_json(dest.with_suffix(".json"), receipt)
            partial.unlink()
            print(f"render {clip['key']} {side} verified", flush=True)
        a, b = [json.loads((R.media(manifest, s) / f"{clip['key']}.json").read_text())["probe"]["streams"][0]
                for s in ("default", "candidate")]
        if any(a[k] != b[k] for k in ("nb_read_frames", "width", "height", "r_frame_rate")):
            raise RuntimeError(f"A/B dimensions, cadence or frame counts differ: {clip['key']}")
        count += 1
        if args.limit and count >= args.limit:
            break


def prepare(args, manifest, manifest_hash):
    root = R.work(manifest) / "review" / manifest["review"]["set_name"]
    root.mkdir(parents=True, exist_ok=True)
    (root / "ready.json").unlink(missing_ok=True)
    rng = random.Random(manifest["review"]["seed"])
    clips = list(manifest["clips"])
    rng.shuffle(clips)
    key = {}
    files = {}
    for i, clip in enumerate(clips, 1):
        pair = f"pair{i:02d}"
        sides = ["default", "candidate"]
        rng.shuffle(sides)
        entry = {"title": clip["record"]["title"], "start": clip["record"]["source"]["start"],
                 "shot": clip["key"], "manifest_sha256": manifest_hash, "settings": {}}
        for label, side in zip(("A", "B"), sides):
            src = R.media(manifest, side) / f"{clip['key']}.mp4"
            R.provenance(src, clip["key"], side, manifest_hash)
            dest = root / f"{pair}_{label}.mkv"
            temporary = dest.with_name(dest.stem + ".partial.mkv")
            checked([args.ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
                     "-i", str(src), "-map", "0:v:0", "-c", "copy", "-metadata", "title=",
                     str(temporary)], root / f"{pair}_{label}.mux.log")
            inspect(args.ffprobe, temporary)
            temporary.replace(dest)
            files[dest.name] = R.digest(dest)
            entry["settings"][label] = {"side": side, **manifest["sides"][side]}
        key[pair] = entry
    atomic_json(root / "key.json", key)
    atomic_json(root / "ready.json", {"manifest_sha256": manifest_hash,
                "key_sha256": R.digest(root / "key.json"), "files": files})
    print(f"prepared {len(key)} blinded pairs at {root}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("render", "prepare"))
    p.add_argument("--manifest", type=Path, default=R.MANIFEST)
    p.add_argument("--clip")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--ffmpeg", default=shutil.which("ffmpeg") or "ffmpeg")
    p.add_argument("--ffprobe", default=shutil.which("ffprobe") or "ffprobe")
    args = p.parse_args()
    LM.below_normal()
    manifest, identity = R.load(args.manifest)
    if args.stage == "render":
        render(args, manifest, identity)
    else:
        prepare(args, manifest, identity)


if __name__ == "__main__":
    main()
