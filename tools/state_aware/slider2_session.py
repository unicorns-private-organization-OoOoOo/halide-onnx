"""Slider session 2: per-shot Chroma Expansion and Path to White picks on colour-unjudged films, with blind repeats.

plan:     pre-register 30 shots (five per colour-unjudged title) over two sittings; the key stays in key/.
amend:    amendment 1, before rendering: every shot uses its film's crop, the union of all per-shot crop proofs.
render:   per shot, a verified lossless source window, RC-v1 analysis and the chroma x PTW grid through the
          qualified guard-rule controller, as HDR10 viewing copies sharing one light metadata. Rerun to resume.
assemble: hard-link one sitting's renders under neutral IDs with seeded order and start cells.
score:    after both sittings, apply the pre-registered repeatability rules and summarise the picks.
"""
import argparse
import datetime
import json
import math
import os
import random
import shutil
import subprocess
import time
from fractions import Fraction
from pathlib import Path

import numpy as np

import brightness2_sources as b2
import loupe
import rc_calibrate as calibrate
import rc_candidate as candidate
import render_ab
import render_calib2

ROOT = Path(__file__).resolve().parents[2]
SESSION = Path("G:/state-aware/slider2")
WORK = Path("C:/tmp/slider2-render")
SOURCES = ROOT / "cmake-build-director/brightness2-validation/sources.json"
PRIOR = [Path(f"G:/state-aware/{name}/key/cohort.json") for name in ("brightness2", "brightness3")]
RATED = {"slider1": Path("G:/state-aware/slider1/shots.json"), "retest1": Path("G:/state-aware/retest1/new/shots.json"),
         "preferences": Path("G:/state-aware/director/preferences.jsonl")}
LONGFORM = {"sicario": (1800, 2520), "the_secret_life_of_walter_mitty": (600, 1320)}
CHROMA = (1.0, 1.1, 1.2, 1.3, 1.4, 1.5)
WHITE = (0.0, 0.25, 0.5, 0.75, 1.0)
AMOUNT, CEILING, TAU = 1.0, 1000, 0.5
SEED, PER_TITLE, FIRST, GAP, PRIOR_GAP = 20261126, 5, 3, 300, 300
LOSSLESS_BT709 = "lossless=1:log-level=error:colorprim=bt709:transfer=bt709:colormatrix=bt709:range=limited"
BT709_FRAMES = "setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv"
PQ_TAGS = ["-color_primaries", "bt2020", "-color_trc", "smpte2084", "-colorspace", "bt2020nc", "-color_range", "tv"]
QUIET = ["-hide_banner", "-loglevel", "error", "-nostdin", "-y"]


def run(command):
    result = subprocess.run(list(map(str, command)), capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(f"{Path(str(command[0])).name} failed: {result.stderr[-2000:]}")
    return result.stdout


def jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=1), encoding="utf-8")


def rated_titles():
    titles = [s["title"] for path in (RATED["slider1"], RATED["retest1"]) for s in json.loads(path.read_text())]
    titles += [p.get("title") or p["clip"] for p in jsonl(RATED["preferences"])]
    return {loupe.title_group(t) for t in titles}


def segments(source):
    low, high = source["content_start"] + 300, source["content_end"] - 600
    cuts = sorted({source["content_start"], *source["cuts"], source["content_end"]})
    return [{"begin": a, "end": b, "start": round(a + .25, 3)} for a, b in zip(cuts, cuts[1:])
            if low <= a and b <= high and b - a >= 6.5]


def unseen(title, start, prior):
    a, b = LONGFORM.get(title, (math.inf, math.inf))
    return not a - PRIOR_GAP <= start <= b + PRIOR_GAP and all(abs(start - p) >= PRIOR_GAP for p in prior.get(title, ()))


def window(ffmpeg, source, segment, directory):
    directory.mkdir(parents=True, exist_ok=True)
    timing = b2.frame_times(ffmpeg, source, segment["start"], directory)
    first, frame = timing["first_seconds"], 1 / float(Fraction(source["rate"]))
    if not segment["start"] - .001 <= first <= segment["start"] + frame + .001 or timing["end_seconds"] > segment["end"] - .249:
        raise ValueError("144-frame window crosses the shot's cut margins")
    crop, proof = b2.crop_window(ffmpeg, source, segment["start"])
    return {"title": source["title"], "title_group": source["title_group"], "path": source["path"],
            "source_sha256": source["sha256"], "pix_fmt": source["pix_fmt"], "width": source["width"],
            "height": source["height"], "rate": source["rate"], "start": segment["start"], "seconds": 6.0, "frames": 144,
            "shot_end": segment["end"], "crop": crop, "crop_proof": proof, "timing": timing,
            "colour_interpretation": source["colour_interpretation"]}


def plan(args):
    key = args.session / "key"
    if (key / "preregistration.json").exists():
        raise SystemExit("slider2 is pre-registered; a plan is never replaced")
    sources = sorted(json.loads(SOURCES.read_text())["sources"], key=lambda s: s["title_group"])
    if overlap := {s["title_group"] for s in sources} & rated_titles():
        raise SystemExit(f"colour-rated titles in the pool: {sorted(overlap)}")
    prior = {}
    for path in PRIOR:
        for shot in json.loads(path.read_text())["shots"]:
            prior.setdefault(shot["source"]["title_group"], []).append(shot["source"]["start"])
    shots, failures = [], []
    for source in sources:
        title = source["title_group"]
        identity = lambda s: [title, source["sha256"], f"{s['begin']:.3f}", f"{s['end']:.3f}"]
        pool = sorted((s for s in segments(source) if unseen(title, s["start"], prior)),
                      key=lambda s: b2.rank("slider2-segments", identity(s), seed=SEED)[0])
        chosen = []
        for segment in pool:
            if any(abs(segment["start"] - c["start"]) < GAP for c in chosen):
                continue
            try:
                chosen.append(window(args.ffmpeg, source, segment, key / "qc" / title / f"{segment['start']:.3f}"))
            except (ValueError, subprocess.SubprocessError) as error:
                failures.append({"title": title, "segment": segment, "reason": str(error)})
            if len(chosen) == PER_TITLE:
                break
        if len(chosen) < PER_TITLE:
            raise SystemExit(f"{title}: only {len(chosen)} usable shots")
        for index, shot in enumerate(chosen):
            shot["sitting"] = 1 if index < FIRST else 2
        shots += chosen
    shots.sort(key=lambda s: b2.rank("slider2-shots", [s["title_group"], s["start"]], seed=SEED)[0])
    for index, shot in enumerate(shots, 1):
        shot["id"] = f"x{index:02d}"
    write_json(key / "shots.json", shots)
    write_json(key / "preregistration.json", {
        "schema": "slider2/1", "written_at": datetime.datetime.now().isoformat(timespec="seconds"), "seed": SEED,
        "purpose": ("Absolute per-shot Chroma Expansion and Path to White picks for the user's D2(b) decision "
                    "(preference-informed per-shot colour, 2026-11-26), and whether those picks repeat."),
        "titles": sorted({s["title_group"] for s in shots}),
        "selection": (f"The six registered brightness2 films, none colour-rated (slider1, retest1, preferences). Shots from "
                      f"brightness2's segment rule (at least 300 s after content start and 600 s before content end, at "
                      f"least 6.5 s long, start 0.25 s after the cut) at least {PRIOR_GAP} s from every brightness2 and "
                      f"brightness3 window and outside the long-form segments widened by {PRIOR_GAP} s; ranked by seeded "
                      f"hash, {PER_TITLE} per title at least {GAP} s apart, each passing brightness2's 144-frame timing "
                      f"and crop proofs."),
        "technical_replacements": failures,
        "grid": {"chroma": CHROMA, "white": WHITE,
                 "intent": {"amount": AMOUNT, "ceiling": CEILING, "ptw": True, "shadow": True, "sky": True},
                 "controller": f"RC-v1 qualified: renderer --rc-guard-control {TAU} on amount x source-analytic capacity"},
        "render": ("Per shot a lossless libx265 copy of the 144 source frames, verified frame by frame, tagged BT.709 "
                   "limited (observed or user-authorized interpretation); each cell an RC reference delivery verified by "
                   "rc_candidate, then HEVC Main10 CQ16 viewing copies sharing the shot's HDR10 light metadata."),
        "renderer_sha256": calibrate.sha(calibrate.BIN / "state_aware_gpu.exe"),
        "code_sha256": {Path(p).name: calibrate.sha(p) for p in (__file__, candidate.__file__, calibrate.__file__, b2.__file__)},
        "sittings": {"1": f"{FIRST} shots per title", "2": (f"{PER_TITLE - FIRST} new shots per title plus every sitting-1 "
                                                             "shot again under new neutral IDs, at least one day later")},
        "task": ("Per shot pick the preferred colour (Left/Right) and white (Up/Down) and accept. 'r' marks a clip recognised "
                 "from an earlier sitting; 'n' marks that the white control made no visible difference. Same room and "
                 "brightness as slider session 1 (normal room), Windows HDR on."),
        "repeat_exclusion": "A repeat is excluded when its sitting-2 viewing is marked recognised ('r').",
        "rules": {
            "chroma": {"metric": "mean |sitting-2 pick - sitting-1 pick| over kept repeats", "learnable_if_at_most": 0.05,
                       "not_learnable_per_shot_if_at_least": 0.08, "between": "inconclusive",
                       "basis": "retest1 pre-registered rule, unchanged"},
            "white": {"metric": ("mean |sitting-2 pick - sitting-1 pick| over kept repeats, also reported without repeats "
                                 "marked 'n' in either viewing"), "learnable_if_at_most": 0.125,
                      "not_learnable_per_shot_if_at_least": 0.2, "between": "inconclusive",
                      "basis": "retest1 rule in grid steps (0.5 and 0.8 steps of 0.25); proposed, user to confirm before sitting 1"}},
        "fitting": ("Picks join slider1 and retest1 as colour preference data. Any fit is pre-registered separately before it "
                    "starts, with leave-one-title-out evaluation against the constant predictor."),
        "inputs_sha256": {"sources": calibrate.sha(SOURCES), **{p.parent.parent.name: calibrate.sha(p) for p in PRIOR},
                          **{name: calibrate.sha(path) for name, path in RATED.items()}}})
    print(json.dumps({"shots": len(shots), "titles": sorted({s["title_group"] for s in shots}),
                      "replacements": len(failures)}))


def frames(ffmpeg, inputs):
    text = run([ffmpeg, *QUIET[:-1], *inputs, "-f", "framemd5", "-hash", "sha256", "-"])
    digests = [line.rsplit(",", 1)[1].strip() for line in text.splitlines() if line and not line.startswith("#")]
    if len(digests) != 144:
        raise ValueError(f"expected 144 decoded frames, got {len(digests)}")
    return digests


def extract(work, shot, ffmpeg):
    receipt = work / "window.json"
    if receipt.exists():
        return json.loads(receipt.read_text())
    path = work / "window.mkv"
    seek = ["-ss", f"{shot['start']:.3f}", "-i", shot["path"], "-map", "0:v:0", "-an", "-sn", "-frames:v", "144",
            "-fps_mode", "passthrough"]
    command = [ffmpeg, *QUIET, *seek, "-vf", BT709_FRAMES, "-c:v", "libx265", "-preset", "ultrafast", "-x265-params", LOSSLESS_BT709,
               "-pix_fmt", shot["pix_fmt"], path]
    run(command)
    if frames(ffmpeg, seek) != frames(ffmpeg, ["-i", path, "-map", "0:v:0"]):
        raise ValueError(f"{shot['id']}: window is not a lossless copy of the source frames")
    record = {"command": list(map(str, command)), "sha256": calibrate.sha(path), "frames_verified": 144}
    write_json(receipt, record)
    return record


def transcode(lossless, hevc, ffmpeg):
    part = hevc.with_suffix(".part")
    run([ffmpeg, *QUIET, "-i", lossless, "-map", "0:v:0", "-pix_fmt", "p010le", "-c:v", "hevc_nvenc", "-profile:v", "main10",
         "-preset", "p7", "-bf", "0", "-rc", "vbr", "-cq", "16", "-b:v", "0", *PQ_TAGS, "-bsf:v",
         "hevc_metadata=colour_primaries=9:transfer_characteristics=16:matrix_coefficients=9:video_full_range_flag=0:chroma_sample_loc_type=0",
         "-f", "hevc", part])
    part.replace(hevc)


def finish(hevc, light, rate, mp4, ffmpeg):
    tagged = hevc.with_suffix(".hdr10.hevc")
    tagged.write_bytes(render_ab.insert_sei(hevc.read_bytes(), render_ab.hdr10_sei(*light)))
    part = mp4.with_suffix(".part.mp4")
    run([ffmpeg, *QUIET, "-r", rate, "-i", tagged, "-c", "copy", *PQ_TAGS, part])
    part.replace(mp4)
    tagged.unlink()


def render_shot(shot, crop, out, args):
    started = time.monotonic()
    work = WORK / shot["id"]
    work.mkdir(parents=True, exist_ok=True)
    extracted = extract(work, shot, args.ffmpeg)
    source = {"path": str(work / "window.mkv"), "source_sha256": extracted["sha256"], "width": 1920, "crop": crop,
              "start": 0, "seconds": 6.0}
    if not (work / "flags.txt").exists():
        candidate.analyze(source, work)
    (work / "analysis.mkv").unlink(missing_ok=True)
    rows, _, raw = candidate.source_input(work / "analysis")
    if len(rows) != 144:
        raise ValueError(f"{shot['id']}: analysis observed {len(rows)} frames")
    flags = np.loadtxt(work / "flags.txt", dtype=int, ndmin=2)
    request = AMOUNT * raw.clip(0, 1)
    cells = {}
    for i, chroma in enumerate(CHROMA):
        for j, white in enumerate(WHITE):
            name, cell = f"c{i}w{j}", work / f"c{i}w{j}"
            got = candidate.deliver(cell, source, rows, flags, request, AMOUNT, chroma, True, white, True, True, CEILING, tau=TAU)
            if not (work / f"{name}.hevc").exists():
                transcode(cell / "output.mkv", work / f"{name}.hevc", args.ffmpeg)
            for big in ("output.mkv", "output.features"):
                (cell / big).unlink(missing_ok=True)
            cells[name] = {"chroma": chroma, "white": white, "delivery": json.loads((cell / "delivery.json").read_text()),
                           "light": [max(r["output_max_channel"] for r in got), max(r["output_mean"] for r in got)],
                           "endpoint_mean": float(np.mean([r["endpoint"] for r in got]))}
    light = [math.ceil(max(c["light"][k] for c in cells.values())) for k in (0, 1)]
    entry = {"width": 1920, "height": candidate.dims(source)[1], "fps": shot["rate"], "frames": 144, "light": light}
    problems = []
    for name, cell in cells.items():
        if not (work / f"{name}.mp4").exists():
            finish(work / f"{name}.hevc", light, shot["rate"], work / f"{name}.mp4", args.ffmpeg)
        cell["file"] = render_calib2.probe_output(args.ffprobe, work / f"{name}.mp4", entry, problems)
    if problems:
        raise RuntimeError("HDR10 viewing copies failed verification: " + "; ".join(problems))
    staging = out.with_name(out.name + ".partial")
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True)
    for name, cell in cells.items():
        shutil.copy2(work / f"{name}.mp4", staging / f"{name}.mp4")
        if calibrate.sha(staging / f"{name}.mp4") != cell["file"]["sha256"]:
            raise RuntimeError(f"copy digest mismatch: {staging / name}")
    write_json(staging / "provenance.json", {
        "status": "hdr_verified", "shot": shot["id"], "crop": crop, "window": extracted, "analysis_frames": len(rows),
        "request": [float(v) for v in request], "flags_sha256": calibrate.sha(work / "flags.txt"),
        "renderer_sha256": calibrate.sha(calibrate.BIN / "state_aware_gpu.exe"), "geometry": entry, "shared_light": light,
        "light_rule": "MaxCLL/MaxFALL: ceil of the shot's largest per-frame output_max_channel/output_mean over all cells",
        "cells": cells, "elapsed_seconds": time.monotonic() - started,
        "completed_at": datetime.datetime.now().isoformat(timespec="seconds")})
    staging.rename(out)
    shutil.rmtree(work)


def render(args):
    prereg = json.loads((args.session / "key/preregistration.json").read_text())
    if calibrate.sha(calibrate.BIN / "state_aware_gpu.exe") != prereg["renderer_sha256"]:
        raise SystemExit("renderer differs from the pre-registered binary")
    amendment = args.session / "key/amendment-1.json"
    crops = json.loads(amendment.read_text())["film_crops"] if amendment.exists() else {}
    shots = sorted(json.loads((args.session / "key/shots.json").read_text()), key=lambda s: (s["sitting"], s["id"]))
    for shot in shots[:args.limit]:
        out = args.session / "render" / shot["id"]
        if not (out / "provenance.json").exists():
            render_shot(shot, crops.get(shot["title_group"], shot["crop"]), out, args)
            print(f"{shot['id']} sitting {shot['sitting']} rendered", flush=True)
    done = sum((args.session / "render" / s["id"] / "provenance.json").exists() for s in shots)
    print(f"{done}/{len(shots)} shots rendered", flush=True)


def amend(args):
    key = args.session / "key"
    path, image = key / "amendment-1.json", Path(args.evidence)
    if path.exists() or any((args.session / f"sitting{n}").exists() for n in (1, 2)):
        raise SystemExit("amendment 1 exists or a sitting is assembled")
    shots = json.loads((key / "shots.json").read_text())
    boxes = {}
    for shot in shots + [s["source"] for p in PRIOR for s in json.loads(p.read_text())["shots"]]:
        boxes.setdefault(shot["title_group"], []).append(shot["crop"])
    film_crops = {}
    for title, crops in sorted(boxes.items()):
        x0, y0 = min(c[2] for c in crops), min(c[3] for c in crops)
        film_crops[title] = [max(c[0] + c[2] for c in crops) - x0, max(c[1] + c[3] for c in crops) - y0, x0, y0]
    changed = {s["id"]: [s["crop"], film_crops[s["title_group"]]] for s in shots if s["crop"] != film_crops[s["title_group"]]}
    if rendered := [i for i in changed if (args.session / "render" / i / "provenance.json").exists()]:
        raise SystemExit(f"rendered shots would change: {rendered}")
    write_json(path, {
        "schema": "slider2-amendment/1", "written_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "amends_sha256": calibrate.sha(key / "preregistration.json"), "shots_sha256": calibrate.sha(key / "shots.json"),
        "before": "any rendering of an affected shot and any rating",
        "reason": ("brightness2's per-shot crop rule treats rows or columns darker than its threshold as borders, so on dark "
                   "scenes it cuts picture content (x04, x06, x08 and x24 lose dark set, sky, field or heads), and the "
                   "registered film crops of Lord of War and Walter Mitty miss their letterbox. Slider 1 and retest 1 used "
                   "one crop per film."),
        "rule": ("Each shot renders with its film's crop: the union of every per-shot crop proof of that film in slider2 "
                 "and brightness2/3. A dark scene can only shrink one detection, never the union."),
        "evidence": {"image": str(image), "sha256": calibrate.sha(image),
                     "content": "registered crop rectangles drawn on the probed source frames of x06, x08, x04 and x24"},
        "film_crops": film_crops, "changed_shots": changed})
    print(json.dumps({"film_crops": film_crops, "changed": len(changed)}))


def readme(session):
    viewer = Path(__file__).with_name("slider_grid_view.py").as_posix()
    command = lambda n: (f"& 'C:/Users/samha/AppData/Local/Programs/Python/Python313/python.exe' '{viewer}' "
                         f"--root={(session / f'sitting{n}').as_posix()} --log={(session / f'sitting{n}.jsonl').as_posix()}")
    (session / "README.txt").write_text(
        "Slider session 2: colour and white per shot. Windows HDR on, same room and brightness as slider session 1.\n"
        "ReShade stays off: the viewer runs mpv without its dxgi.dll proxy; C:/mpv itself is unchanged.\n"
        "Do not open key/ or render/ until both sittings are scored.\n\n"
        "Sitting 1 (18 shots, about 20 minutes):\n   " + command(1) + "\n\n"
        "Sitting 2 (30 shots, about 35 minutes), at least one day after sitting 1:\n   " + command(2) + "\n\n"
        "Keys in the mpv window:\n"
        "   Left/Right  less/more colour        Up/Down  more/less path to white (whites pulled to neutral)\n"
        "   Enter or Space accepts the shot     q or Escape stops without logging it; rerunning resumes\n"
        "   r  you recognise this exact clip from an earlier sitting\n"
        "   n  the white control makes no visible difference on this shot\n"
        "Each shot starts at a random setting and loops; the bars show the position on each control.\n",
        encoding="utf-8")


def assemble(args):
    key, n = args.session / "key", args.sitting
    target = args.session / f"sitting{n}"
    if target.exists():
        raise SystemExit(f"{target} exists; refusing to reshuffle")
    ids = [s["id"] for s in json.loads((key / "shots.json").read_text()) if s["sitting"] == n or (n == 2 and s["sitting"] == 1)]
    missing = [i for i in ids if not (args.session / "render" / i / "provenance.json").exists()]
    if missing:
        raise SystemExit(f"not rendered yet: {missing}")
    rng = random.Random(SEED + n if args.seed is None else args.seed)
    rng.shuffle(ids)
    viewings, mapping = [], {}
    for index, shot_id in enumerate(ids, 1):
        neutral, source = f"{'ab'[n - 1]}{index:02d}", args.session / "render" / shot_id
        (target / neutral).mkdir(parents=True)
        for name in json.loads((source / "provenance.json").read_text())["cells"]:
            os.link(source / f"{name}.mp4", target / neutral / f"{name}.mp4")
        viewings.append({"shot_id": neutral, "start": [rng.randrange(len(CHROMA)), rng.randrange(len(WHITE))]})
        mapping[neutral] = shot_id
    write_json(target / "shots.json", viewings)
    write_json(target / "grid.json", {"chroma": CHROMA, "white": WHITE})
    write_json(key / f"sitting{n}_key.json", mapping)
    readme(args.session)
    print(f"sitting {n}: {len(viewings)} shots in {target}")


def verdict(value, rule):
    if value is None:
        return None
    return ("not learnable per shot" if value >= rule["not_learnable_per_shot_if_at_least"] else
            "learnable" if value <= rule["learnable_if_at_most"] else "inconclusive")


def score(args):
    key = args.session / "key"
    prereg, shots = json.loads((key / "preregistration.json").read_text()), json.loads((key / "shots.json").read_text())
    picks = {}
    for n in (1, 2):
        mapping, log = json.loads((key / f"sitting{n}_key.json").read_text()), {r["shot"]: r for r in jsonl(args.session / f"sitting{n}.jsonl")}
        if missing := sorted(set(mapping) - set(log)):
            raise SystemExit(f"sitting {n}: picks missing for {missing}")
        for neutral, shot_id in mapping.items():
            picks.setdefault(shot_id, {})[n] = log[neutral]
    repeats = [p for p in picks.values() if len(p) == 2]
    kept = [p for p in repeats if not p[2].get("seen_before")]
    visible = [p for p in kept if not (p[1].get("no_white_difference") or p[2].get("no_white_difference"))]
    mae = lambda axis, pairs: sum(abs(p[1][axis] - p[2][axis]) for p in pairs) / len(pairs) if pairs else None
    first = [p[min(p)] for p in picks.values()]
    title = {s["id"]: s["title_group"] for s in shots}
    spread = {axis: float(np.mean(np.abs(np.array([f[axis] for f in first]) - np.median([f[axis] for f in first]))))
              for axis in ("chroma", "white")}
    result = {
        "repeats": len(repeats), "kept": len(kept), "white_visible": len(visible),
        "chroma_mae": mae("chroma", kept), "chroma_verdict": verdict(mae("chroma", kept), prereg["rules"]["chroma"]),
        "white_mae": mae("white", kept), "white_verdict": verdict(mae("white", kept), prereg["rules"]["white"]),
        "white_mae_visible": mae("white", visible), "white_verdict_visible": verdict(mae("white", visible), prereg["rules"]["white"]),
        "report_only": {
            "constant_predictor_mae_first_picks": spread, "first_picks": len(first),
            "drift_sitting2_minus_sitting1": {axis: float(np.mean([p[2][axis] - p[1][axis] for p in kept])) if kept else None
                                             for axis in ("chroma", "white")},
            "median_by_title": {t: {axis: float(np.median([picks[s][min(picks[s])][axis] for s in picks if title[s] == t]))
                                    for axis in ("chroma", "white")} for t in sorted(set(title.values()))},
            "no_white_difference": sum(bool(r.get("no_white_difference")) for p in picks.values() for r in p.values()),
            "censored": sum(bool(r.get("censored")) for p in picks.values() for r in p.values())}}
    write_json(key / "result.json", result)
    print(json.dumps(result, indent=1))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=("plan", "amend", "render", "assemble", "score"))
    parser.add_argument("--session", type=Path, default=SESSION)
    parser.add_argument("--sitting", type=int, choices=(1, 2))
    parser.add_argument("--limit", type=int, help="render at most this many shots in sitting order")
    parser.add_argument("--ffmpeg", default=shutil.which("ffmpeg"))
    parser.add_argument("--ffprobe", default=shutil.which("ffprobe"))
    parser.add_argument("--evidence", help="amend: the image showing why the amendment is needed")
    parser.add_argument("--seed", type=int, help="assemble: shuffle seed set by an amendment, replacing SEED + sitting")
    args = parser.parse_args()
    if args.step == "assemble" and not args.sitting:
        parser.error("assemble needs --sitting")
    if args.step == "render" and WORK.drive.upper() == "G:":
        parser.error("render work must be on the local disk")
    {"plan": plan, "amend": amend, "render": render, "assemble": assemble, "score": score}[args.step](args)


if __name__ == "__main__":
    main()
