"""Brightness3 default-setting check: stratified selection, 3-cell render and blinded publication."""
import argparse
import datetime
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np

import audit_brightness_loupe as A
import brightness2_sources as S
import render_ab as R
import render_brightness as B
import render_calib2 as C
from brightness2_prepare import raw_decode

ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT = "brightness3-default-check"
SEED = 202611101
DESIGN = ROOT / "docs/research/brightness3-default-check.md"
B2 = ROOT / "cmake-build-director/brightness2-validation"
CELLS = (("current", 1.1, 700.0), ("candidate", 1.6, 1500.0), ("intermediate", 1.35, 1100.0))


def segment_luma(ffmpeg, source, seg):
    cw, ch, cx, cy = source["crop"]
    middle = (seg["begin"] + seg["end"]) / 2
    command = [ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-ss", f"{middle:.3f}", "-i", source["path"],
               "-map", "0:v:0", "-an", "-sn", "-frames:v", "1",
               "-vf", f"crop={cw}:{ch}:{cx}:{cy},scale=64:-2,format=gray", "-f", "rawvideo", "pipe:1"]
    data = subprocess.run(command, capture_output=True, check=True, timeout=120).stdout
    if not data:
        raise ValueError("no luma frame decoded")
    return float(np.frombuffer(data, np.uint8).mean())


def select(work, ffmpeg):
    out = work / "cohort.json"
    if out.exists():
        raise ValueError("brightness3 cohort already bound")
    sources = A.load(B2 / "sources.json")["sources"]
    prior = A.load(B2 / "cohort.json")["shots"]
    luma_path = work / "segment-luma.json"
    lumas = A.load(luma_path) if luma_path.exists() else {}
    shots, failures, strata = [], [], {}
    for source in sources:
        stat = Path(source["path"]).stat()
        if (stat.st_size, stat.st_mtime_ns) != (source["size_bytes"], source["mtime_ns"]):
            raise ValueError(f"{source['title']}: source changed since registration")
        taken = [s["source"]["start"] for s in prior if s["source"]["title_group"] == source["title_group"]]
        low, high = source["content_start"] + 300, source["content_end"] - 600
        cuts = sorted(set([source["content_start"], *source["cuts"], source["content_end"]]))
        segments = []
        for begin, end in zip(cuts, cuts[1:]):
            start = round(begin + .25, 3)
            if begin < low or end > high or end - begin < 6.5 or any(abs(start - t) < 600 for t in taken):
                continue
            identity = [source["title_group"], source["sha256"], f"{begin:.3f}", f"{end:.3f}"]
            segments.append({"begin": begin, "end": end, "start": start, "identity": identity,
                             "rank": S.rank("segments", identity, SEED)[0]})
        key = source["title_group"]
        if key not in lumas or len(lumas[key]) != len(segments):
            print(f"LUMA {source['title']}: {len(segments)} eligible segments", flush=True)
            lumas[key] = [segment_luma(ffmpeg, source, seg) for seg in segments]
            A.atomic_json(luma_path, lumas)
        for seg, value in zip(segments, lumas[key]):
            seg["luma"] = value
        median = float(np.median(lumas[key]))
        halves = {"dark": [s for s in segments if s["luma"] < median], "bright": [s for s in segments if s["luma"] >= median]}
        strata[key] = {"segments": len(segments), "median_luma": median}
        chosen = []
        for stratum in ("dark", "bright"):
            for seg in sorted(halves[stratum], key=lambda s: (s["rank"], s["identity"])):
                if any(abs(seg["start"] - c["source"]["start"]) < 600 for c in chosen):
                    continue
                directory = work / "source-qc" / key / f"{seg['begin']:.3f}"
                directory.mkdir(parents=True, exist_ok=True)
                try:
                    timing = S.frame_times(ffmpeg, source, seg["start"], directory)
                    tolerance = 1 / (24000 / 1001) + .001
                    if timing["first_seconds"] > seg["start"] + tolerance or timing["end_seconds"] > seg["end"] - .25 + .001:
                        raise ValueError("144-frame window crosses cut margin")
                    crop, crop_proof = S.crop_window(ffmpeg, source, seg["start"])
                except (ValueError, subprocess.SubprocessError) as error:
                    failures.append({"title": source["title"], "stratum": stratum, "segment": seg["identity"], "reason": str(error)})
                    continue
                chosen.append({"stratum": stratum, "segment_identity": seg["identity"], "segment_luma": seg["luma"],
                               "source_timing": timing, "crop_proof": crop_proof,
                               "source": {"title": source["title"], "title_group": key, "path": source["path"],
                                          "source_sha256": source["sha256"], "source_size": source["size_bytes"],
                                          "source_mtime_ns": source["mtime_ns"], "width": source["width"],
                                          "height": source["height"], "pix_fmt": source["pix_fmt"], "fps": source["fps"],
                                          "rate": source["rate"], "start": seg["start"], "seconds": 6.0, "frames": 144,
                                          "crop": crop, "shot_end": seg["end"]}})
                break
            else:
                raise ValueError(f"{source['title']}: no technically valid {stratum} window")
        shots.extend(chosen)
        print(f"SELECTED {source['title']}: dark + bright windows", flush=True)
    shots.sort(key=lambda s: S.rank("review-shots", s["segment_identity"], SEED))
    for index, shot in enumerate(shots, 1):
        shot["id"] = f"w{index:02d}"
    A.atomic_json(out, {"schema": 1, "experiment": EXPERIMENT, "seed": SEED, "design_sha256": A.sha(DESIGN),
                        "excluded_brightness2_shots": [s["id"] for s in prior],
                        "strata": strata, "technical_replacements": failures, "shots": shots})
    print(f"COHORT BOUND: {len(shots)} shots, {len(failures)} technical exclusions", flush=True)


def render(work, ffmpeg, ffprobe, stream):
    cohort = A.load(work / "cohort.json")
    session = work / "session"
    if (session / "manifest.json").exists():
        raise ValueError("session already rendered")
    R.FFMPEG, R.STREAM, C.ORDER = ffmpeg, stream, "D>J>V"
    public, private = [], []
    for shot in cohort["shots"]:
        sid, source = shot["id"], shot["source"]
        directory = work / "renders" / sid
        directory.mkdir(parents=True, exist_ok=True)
        command, height = R.decode_command(source, source["start"], 6, frames=144, hwaccel=True)
        raw = directory / "source.raw"
        raw_decode(command, raw, 144 * 1920 * height * 6)
        cells, light = {}, [0, 0]
        for name, budget, amp in CELLS:
            setting = {"emult": 1.0, "look": 1.25, "budget_factor": budget, "amp_max": amp}
            cll, fall, cmds = C.render_side(raw, height, 144, source["rate"], setting, directory / f"{name}.hevc",
                                           directory, f"{sid}.{name}", white_log=directory / f"{name}.white.log")
            cells[name] = {"budget_factor": budget, "amp_max": amp, "commands": cmds}
            light = [max(light[0], cll), max(light[1], fall)]
        entry = {"width": 1920, "height": height, "frames": 144, "fps": source["rate"], "light": light}
        groups, timing = {}, None
        for name, cell in cells.items():
            target = directory / f"{name}.mp4"
            cell["commands"]["mux"] = C.finish_side(directory / f"{name}.hevc", light, source["rate"], target)
            problems = []
            probe = C.probe_output(ffprobe, target, entry, problems)
            if problems or not probe["frame_timing_complete"]:
                raise ValueError(f"{sid}/{name}: HDR10/timing verification failed: {problems}")
            if timing is not None and probe["frame_timing_sha256"] != timing:
                raise ValueError(f"{sid}: frame timing differs between cells")
            timing = probe["frame_timing_sha256"]
            decoded = B.decode_delivered(ffmpeg, target, height, 144, directory, name)
            groups.setdefault(decoded, {"cells": [], "file": target})["cells"].append(name)
        ordered = sorted(groups.items(), key=lambda g: S.rank("candidate-labels", [shot["segment_identity"], g[0]], SEED))
        candidates = []
        for index, (decoded, group) in enumerate(ordered, 1):
            cid = f"c{index:02d}"
            relative = f"media/{sid}/{cid}.mp4"
            (session / relative).parent.mkdir(parents=True, exist_ok=True)
            digest = B.copy_verified(group["file"], session / relative)
            candidates.append({"id": cid, "file": relative, "sha256": digest, "decoded_sha256": decoded, "frames": 144, "rate": source["rate"]})
            for name in group["cells"]:
                cells[name]["candidate_id"] = cid
        start_index = min(range(len(ordered)), key=lambda i: S.rank("initial-candidate", [shot["segment_identity"], ordered[i][0]], SEED))
        public.append({"id": sid, "critic_start_index": start_index, "candidates": candidates})
        private.append({"id": sid, "stratum": shot["stratum"], "source": source, "cells": cells, "light": light,
                        "window_sha": A.sha(raw), "decode_command": command})
        raw.unlink()
        for name in cells:
            (directory / f"{name}.mp4").unlink()
        print(f"RENDERED {len(public)}/12: {sid}, {len(candidates)} unique candidates", flush=True)
    issues = A.load(ROOT / "cmake-build-director/brightness1-plan.json")["issues"]
    manifest = {"schema": 1, "experiment": EXPERIMENT, "mode": "critic_only", "design_sha256": cohort["design_sha256"],
                "issues": issues, "shots": public, "trials": []}
    A.atomic_json(session / "manifest.json", manifest)
    (session / "key").mkdir(exist_ok=True)
    A.atomic_json(session / "key/render.json", {"schema": 1, "manifest_sha256": A.sha(session / "manifest.json"), "shots": private})
    B.copy_verified(work / "cohort.json", session / "key/cohort.json")
    print("MEDIA COMPLETE", flush=True)


def publish(work, output):
    session = work / "session"
    if output.exists():
        raise ValueError("review destination exists; refuse overwrite")
    manifest = A.load(session / "manifest.json")
    count = sum(len(s["candidates"]) for s in manifest["shots"])
    code = {n: A.sha(Path(__file__).with_name(n)) for n in ("brightness3_review.py", "brightness3_review.lua", "brightness3_analyze.py")}
    A.atomic_json(session / "verification.json", {"schema": 1, "status": "passed", "experiment": EXPERIMENT, "mode": "critic_only",
        "manifest_sha256": A.sha(session / "manifest.json"), "render_sha256": A.sha(session / "key/render.json"),
        "cohort_sha256": A.sha(session / "key/cohort.json"), "code_sha256": code,
        "counts": {"shots": len(manifest["shots"]), "candidates": count, "trials": 0},
        "sealed_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(), "problems": []})
    for path in sorted(session.rglob("*")):
        if path.is_file():
            destination = output / path.relative_to(session)
            destination.parent.mkdir(parents=True, exist_ok=True)
            B.copy_verified(path, destination)
    (output / "ratings").mkdir(exist_ok=True)
    print(f"READY: {count} usability judgments; no preference trials. Session={output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("select", "render", "publish"))
    parser.add_argument("--work", type=Path, default=ROOT / "cmake-build-director/brightness3-default")
    parser.add_argument("--output", type=Path, default=Path("G:/state-aware/brightness3"))
    parser.add_argument("--ffmpeg", required=True)
    parser.add_argument("--ffprobe")
    parser.add_argument("--stream")
    args = parser.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    if args.stage == "select":
        select(args.work, args.ffmpeg)
    elif args.stage == "render":
        render(args.work, args.ffmpeg, args.ffprobe, args.stream)
    else:
        publish(args.work, args.output)


if __name__ == "__main__":
    main()
