"""Brightness1 2x2 renderer: decode once per shot, four cells, shared HDR10 light."""
import argparse
import hashlib
import json
import random
import shutil
import subprocess
import sys
from pathlib import Path

import render_ab as R
import render_calib2 as C
import render_slider as SL

SCHEMA = 1
EXPERIMENT = "brightness1"
EXPECTED_SEED = 202611071
EXPECTED_FIXED = {"order": "D>J>V", "gain": 1.6, "deband_floor": 4.0, "emult": 1.0,
                  "look": 1.25, "v4_fixes": "ptw,taper,sky", "white": "shot"}
CELL_SPECS = (("b0a0", 1.1, 700.0), ("b0a1", 1.1, 1500.0),
              ("b1a0", 1.6, 700.0), ("b1a1", 1.6, 1500.0))
CELL_IDS = tuple(c[0] for c in CELL_SPECS)
EXPECTED_EDGES = {("budget_at_700", "b0a0", "b1a0"), ("budget_at_1500", "b0a1", "b1a1"),
                  ("amp_at_1.1", "b0a0", "b0a1"), ("amp_at_1.6", "b1a0", "b1a1")}


class Failure(RuntimeError):
    pass


def sha_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 22):
            digest.update(chunk)
    return digest.hexdigest()


def copy_verified(source, destination):
    digest = sha_file(source)
    if destination.exists():
        if sha_file(destination) != digest:
            raise Failure(f"{destination}: collision; refusing overwrite")
        return digest
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".tmp")
    shutil.copyfile(source, temporary)
    if sha_file(temporary) != digest:
        raise Failure(f"{destination}: copy digest mismatch")
    temporary.rename(destination)
    if sha_file(destination) != digest:
        raise Failure(f"{destination}: published digest mismatch")
    return digest


def atomic_json(path, obj):
    raw = json.dumps(obj, indent=1).encode("utf-8")
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(raw)
    tmp.replace(path)
    return raw


def atomic_bytes(path, raw):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(raw)
    tmp.replace(path)


def code_hashes():
    here = Path(__file__).parent
    return {"render_brightness": sha_file(Path(__file__)),
            "render_ab": sha_file(here / "render_ab.py"),
            "render_calib2": sha_file(here / "render_calib2.py"),
            "render_slider": sha_file(here / "render_slider.py")}


def load_plan(path):
    raw = Path(path).read_bytes()
    plan = json.loads(raw.decode("utf-8"))
    if plan.get("schema") != 1 or plan.get("experiment") != EXPERIMENT:
        raise Failure("plan must be schema 1 experiment brightness1")
    if int(plan.get("seed", -1)) != EXPECTED_SEED:
        raise Failure("plan seed must be 202611071")
    seconds = float(plan["seconds"])
    if seconds <= 0:
        raise Failure("plan seconds must be positive")
    if int(plan.get("width", 0)) != 1920 or int(R.WIDTH) != 1920:
        raise Failure("plan width must be 1920")
    for key, want in EXPECTED_FIXED.items():
        if plan.get("fixed", {}).get(key) != want:
            raise Failure(f"plan fixed.{key} must be {want!r}")
    cells = plan.get("cells", [])
    if [(c["id"], float(c["budget_factor"]), float(c["amp_max"])) for c in cells] != \
            [(c[0], c[1], c[2]) for c in CELL_SPECS]:
        raise Failure("plan cells must be exactly b0a0:1.1/700 b0a1:1.1/1500 b1a0:1.6/700 b1a1:1.6/1500")
    edges = {(e["id"], e["low"], e["high"]) for e in plan.get("edges", [])}
    if edges != EXPECTED_EDGES or len(plan.get("edges", [])) != 4:
        raise Failure("plan edges must be the four unique frozen oriented pairs")
    shots = plan.get("shots", [])
    if not shots:
        raise Failure("plan has no shots")
    ids = set()
    for shot in shots:
        sid = shot.get("id")
        if not sid or sid in ids:
            raise Failure(f"bad or duplicate shot id {sid!r}")
        ids.add(sid)
        src = shot.get("source", {})
        for k in ("shot_id", "title", "path", "start", "crop"):
            if k not in src:
                raise Failure(f"{sid}: source missing {k}")
        if not isinstance(src["crop"], list) or len(src["crop"]) != 4:
            raise Failure(f"{sid}: source crop must be [w,h,x,y]")
        if float(src["start"]) < 0:
            raise Failure(f"{sid}: negative start")
        if not src["path"] or not src["title"] or not src["shot_id"]:
            raise Failure(f"{sid}: source path/title/shot_id must be nonblank")
    for issue in plan.get("issues", []):
        if not issue.get("kind") or not isinstance(issue.get("directions", []), list):
            raise Failure(f"bad issue entry {issue!r}")
    return raw, plan


def check_runtime(plan, stream, ffmpeg, ffprobe):
    for name, path in (("stream", stream), ("ffmpeg", ffmpeg), ("ffprobe", ffprobe)):
        want = (plan.get("runtime") or {}).get(f"{name}_sha256")
        got = sha_file(path)
        if want and got != want:
            raise Failure(f"{name} hash {got[:16]} != plan runtime {want[:16]}")




def decode_delivered(ffmpeg, mkv, height, frames, work, tag):
    out = work / f"{tag}.delivered.yuv"
    err = work / f"{tag}.delivered.err"
    command = [ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin",
               "-i", str(mkv), "-map", "0:v:0", "-fps_mode", "passthrough",
               "-pix_fmt", "yuv420p10le", "-f", "rawvideo", "-y", str(out)]
    with open(err, "wb") as log:
        code = subprocess.run(command, stderr=log).returncode
    if code:
        raise Failure(f"{tag}: delivered decode exit {code}: {C.tail(err)}")
    expect = frames * 1920 * height * 3
    observed = out.stat().st_size
    if observed != expect:
        raise Failure(f"{tag}: delivered {observed} bytes != {expect}")
    digest = sha_file(out)
    out.unlink()
    return digest


def render_shot(shot, seconds, ffmpeg, ffprobe, work):
    info, rate = SL.source_info(shot["source"], ffprobe)
    start = float(shot["source"]["start"])
    raw, height, frames, decode_cmd = C.decode_to_file(info, start, seconds, rate, work, hwaccel=True)
    window_sha = sha_file(raw)
    st = Path(shot["source"]["path"]).stat()
    src_id = {"size": st.st_size, "mtime": st.st_mtime}
    measured, commands, decoded = [], {"decode": decode_cmd}, {}
    for cid, bf, am in CELL_SPECS:
        print(f"  cell {cid} budget={bf} amp={am}", flush=True)
        setting = {"emult": 1.0, "look": 1.25,
                   "budget_factor": float(bf), "amp_max": float(am)}
        tag = f"{shot['id']}.{cid}"
        cll, fall, cmds = C.render_side(raw, height, frames, rate, setting,
                                        work / f"{cid}.hevc", work, tag,
                                        white_log=work / f"{cid}.white.log")
        measured.append((cll, fall))
        commands[cid] = cmds
    light = [max(m[0] for m in measured), max(m[1] for m in measured)]
    for cid, bf, am in CELL_SPECS:
        mp4 = work / f"{cid}.mp4"
        commands[cid]["mux"] = C.finish_side(work / f"{cid}.hevc", light, rate, mp4)
        entry = {"source": info, "start": start, "seconds": seconds,
                 "fps": rate, "width": 1920, "height": height, "frames": frames,
                 "light": list(light), "order": C.ORDER}
        problems = []
        probe = C.probe_output(ffprobe, mp4, entry, problems)
        if problems:
            raise Failure(f"{shot['id']}/{cid}: {problems[0]}")
        if not probe["frame_timing_complete"]:
            raise Failure(f"{shot['id']}/{cid}: missing decoded frame timestamps")
        td = probe["frame_timing_sha256"]
        dsha = decode_delivered(ffmpeg, mp4, height, frames, work, cid)
        decoded[cid] = {"probe": probe, "decoded_sha256": dsha, "timing_sha256": td,
                        "mp4": str(mp4), "cll_fall": [probe["light"][0], probe["light"][1]]}
    raw.unlink()
    return {"rate": rate, "height": height, "frames": frames, "light": light,
            "window_sha": window_sha, "source_id": src_id,
            "commands": commands, "decoded": decoded}


def verify_source_window(shot, record, seconds, ffprobe, work):
    info, rate = SL.source_info(shot["source"], ffprobe)
    raw, height, frames, _ = C.decode_to_file(
        info, float(shot["source"]["start"]), seconds, rate, work, hwaccel=True)
    expected = record["key_shot"]["provenance"]
    if (rate != expected["rate"] or height != expected["height"] or frames != expected["frames"] or
            sha_file(raw) != record["window_sha"]):
        raise Failure(f"resume: {shot['id']} decoded source window changed; refusing reuse")
    raw.unlink()


def schedule_shot(shot_id, cand_of_cell, plan_edges, rng, start):
    pair_to_edges = {}
    for edge in plan_edges:
        pair = tuple(sorted((cand_of_cell[edge["low"]], cand_of_cell[edge["high"]])))
        pair_to_edges.setdefault(pair, []).append(edge)
    pairs = sorted(pair_to_edges)
    rng.shuffle(pairs)
    trials, edge_rows = [], []
    for pair in pairs:
        edges = pair_to_edges[pair]
        if pair[0] == pair[1]:
            for edge in edges:
                edge_rows.append((edge, None))
            continue
        sides = list(pair)
        if rng.randrange(2):
            sides = sides[::-1]
        tid = f"p{start + len(trials) + 1:03d}"
        trials.append({"id": tid, "shot_id": shot_id, "A": sides[0],
                       "B": sides[1], "start_index": rng.randrange(2)})
        for edge in edges:
            edge_rows.append((edge, tid))
    rng.shuffle(edge_rows)
    return trials, edge_rows


def build_all(plan_raw, plan, ffmpeg, stream, ffprobe, staging, output):
    protocol_sha = sha_bytes(plan_raw)
    seconds = float(plan["seconds"])
    master = random.Random(EXPECTED_SEED)
    shot_order = [s["id"] for s in plan["shots"]]
    master.shuffle(shot_order)
    by_id = {s["id"]: s for s in plan["shots"]}
    state_path = staging / "brightness_state.json"
    state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.is_file() else {}
    hashes = code_hashes()
    tool_sha = {"stream": sha_file(stream), "ffmpeg": sha_file(ffmpeg),
                "ffprobe": sha_file(ffprobe)}
    if state and state.get("protocol_sha256") != protocol_sha:
        raise Failure("resume: plan bytes changed")
    if state and state.get("shot_order") and state["shot_order"] != shot_order:
        raise Failure("resume: seed schedule changed")
    if state and (state.get("code_sha256") != hashes or state.get("tool_sha256") != tool_sha):
        raise Failure("resume: code/tool bytes changed")
    (output / "verification.json").unlink(missing_ok=True)
    state.setdefault("shot_order", shot_order)
    state.setdefault("shots", {})
    state["protocol_sha256"] = protocol_sha
    state["code_sha256"] = hashes
    state["tool_sha256"] = tool_sha
    staging.mkdir(parents=True, exist_ok=True)
    atomic_json(state_path, state)
    media = output / "media"
    media.mkdir(parents=True, exist_ok=True)
    shots_out, key_shots, trials = [], [], []
    for sid in shot_order:
        print(f"shot {sid} ({len(shots_out)+1}/{len(shot_order)})", flush=True)
        shot = by_id[sid]
        work = staging / sid
        work.mkdir(parents=True, exist_ok=True)
        cand_rng = random.Random(f"{EXPECTED_SEED}:{sid}:candidates")
        sched_rng = random.Random(f"{EXPECTED_SEED}:{sid}:schedule")
        critic_rng = random.Random(f"{EXPECTED_SEED}:{sid}:critic")
        rec = state["shots"].get(sid)
        if rec:
            ok = (rec.get("window_sha") and rec.get("source_id") and
                  Path(shot["source"]["path"]).stat().st_size == rec["source_id"]["size"] and
                  Path(shot["source"]["path"]).stat().st_mtime == rec["source_id"]["mtime"])
            files_ok = all((output / c["file"]).is_file() and
                           sha_file(output / c["file"]) == c["sha256"]
                           for c in rec.get("candidates", []))
            if not (ok and files_ok):
                raise Failure(f"resume: {sid} media/identity mismatch; refusing overwrite")
            verify_source_window(shot, rec, seconds, ffprobe, work)
            cand_of_cell = {c["id"]: c["candidate_id"] for c in rec["cells"]}
            trials_out, edge_rows = schedule_shot(sid, cand_of_cell, plan["edges"],
                                                 sched_rng, len(trials))
            if trials_out != rec.get("trials", []):
                raise Failure(f"resume: {sid} schedule not reproducible")
            shots_out.append(rec["manifest_shot"])
            key_shots.append(rec["key_shot"])
            trials.extend(rec["trials"])
            continue
        rendered = render_shot(shot, seconds, ffmpeg, ffprobe, work)
        # all candidates must share timing/geometry/presentation before any dedup
        ref = rendered["decoded"][CELL_IDS[0]]
        ref_probe = ref["probe"]
        for cid in CELL_IDS[1:]:
            p = rendered["decoded"][cid]["probe"]
            for f in ("width", "height", "frame_count", "r_frame_rate",
                      "duration", "stream_start_time", "format_start_time",
                      "first_pts", "first_pts_time"):
                if p[f] != ref_probe[f]:
                    raise Failure(f"{sid}: {f} differs across candidates ({p[f]!r} != {ref_probe[f]!r})")
            if rendered["decoded"][cid]["timing_sha256"] != ref["timing_sha256"]:
                raise Failure(f"{sid}: per-frame timing differs across candidates")
        groups = []
        for cid in CELL_IDS:
            dec = rendered["decoded"][cid]
            key = dec["decoded_sha256"]
            hit = next((g for g in groups if g["key"] == key), None)
            if hit is None:
                groups.append({"key": key, "digest": dec["decoded_sha256"], "cells": [cid]})
            else:
                hit["cells"].append(cid)
        cand_rng.shuffle(groups)
        cand_of_cell, cand_list = {}, []
        for n, group in enumerate(groups, 1):
            cid = f"c{n:02d}"
            dest = media / sid / f"{cid}.mp4"
            src_mp4 = rendered["decoded"][group["cells"][0]]["mp4"]
            copied_sha = copy_verified(src_mp4, dest)
            cand_list.append({"id": cid, "file": f"media/{sid}/{cid}.mp4",
                              "sha256": copied_sha,
                              "decoded_sha256": group["digest"]})
            for cell in group["cells"]:
                cand_of_cell[cell] = cid
        critic_start = critic_rng.randrange(len(cand_list))
        trials_out, edge_rows = schedule_shot(sid, cand_of_cell, plan["edges"],
                                             sched_rng, len(trials))
        trials.extend(trials_out)
        manifest_shot = {"id": sid, "critic_start_index": critic_start,
                         "candidates": cand_list}
        by_cell = {c: next(x for x in plan["cells"] if x["id"] == c) for c in CELL_IDS}
        white_dir = output / "key" / "white" / sid
        white_dir.mkdir(parents=True, exist_ok=True)
        white_refs = {}
        for c in CELL_IDS:
            src_log = work / f"{c}.white.log"
            dest_log = white_dir / f"{c}.log"
            copied_sha = copy_verified(src_log, dest_log)
            white_refs[c] = {"file": f"key/white/{sid}/{c}.log", "sha256": copied_sha}
        key_shot = {"id": sid, "source": shot["source"],
                    "cells": [{"id": c, "budget_factor": float(by_cell[c]["budget_factor"]),
                               "amp_max": float(by_cell[c]["amp_max"]),
                               "candidate_id": cand_of_cell[c]} for c in CELL_IDS],
                    "edges": [{"id": e["id"], "low": e["low"], "high": e["high"],
                               "low_candidate": cand_of_cell[e["low"]],
                               "high_candidate": cand_of_cell[e["high"]],
                               "trial_id": tid} for e, tid in edge_rows],
                    "provenance": {"commands": rendered["commands"],
                                   "light": rendered["light"],
                                   "window_sha": rendered["window_sha"],
                                   "source_size": rendered["source_id"]["size"],
                                   "source_mtime": rendered["source_id"]["mtime"],
                                   "rate": rendered["rate"], "height": rendered["height"],
                                   "frames": rendered["frames"],
                                   "white_policy": "shot",
                                   "white_policy_note": ("WHITE=shot fresh state per cell; "
                                                         "realized shot-white may couple with "
                                                         "controls by design"),
                                   "code_sha256": dict(hashes),
                                   "tool_sha256": dict(tool_sha),
                                   "per_cell": {c: {"decoded_sha256": rendered["decoded"][c]["decoded_sha256"],
                                                   "timing_sha256": rendered["decoded"][c]["timing_sha256"],
                                                   "probe": rendered["decoded"][c]["probe"],
                                                   "white_log": white_refs[c]} for c in CELL_IDS}}}
        shots_out.append(manifest_shot)
        key_shots.append(key_shot)
        state["shots"][sid] = {"window_sha": rendered["window_sha"],
                               "source_id": rendered["source_id"],
                               "candidates": cand_list, "cells": key_shot["cells"],
                               "trials": trials_out, "manifest_shot": manifest_shot,
                               "key_shot": key_shot}
        atomic_json(state_path, state)
        for c in CELL_IDS:
            (work / f"{c}.mp4").unlink(missing_ok=True)
    if sorted(s["id"] for s in shots_out) != sorted(shot_order):
        raise Failure("internal: shot set changed during build")
    manifest = {"schema": 1, "experiment": EXPERIMENT,
                "protocol_sha256": protocol_sha, "issues": plan["issues"],
                "shots": shots_out, "trials": trials}
    manifest_raw = atomic_json(output / "manifest.json", manifest)
    key = {"schema": 1, "protocol_sha256": protocol_sha,
           "manifest_sha256": sha_bytes(manifest_raw), "shots": key_shots}
    (output / "key").mkdir(parents=True, exist_ok=True)
    atomic_json(output / "key" / "render.json", key)
    atomic_bytes(output / "key" / "protocol.json", plan_raw)
    return manifest, key


def verify_output(output, manifest, key, ffprobe):
    problems, files = [], {}
    for shot in manifest["shots"]:
        kshot = next(s for s in key["shots"] if s["id"] == shot["id"])
        entry = {"width": 1920, "height": kshot["provenance"]["height"],
                 "frames": kshot["provenance"]["frames"],
                 "fps": kshot["provenance"]["rate"],
                 "light": kshot["provenance"]["light"]}
        for cand in shot["candidates"]:
            path = output / cand["file"]
            if not path.is_file():
                problems.append(f"{cand['file']}: missing")
                continue
            sub = []
            probe = C.probe_output(ffprobe, path, entry, sub)
            problems.extend(sub)
            td = probe["frame_timing_sha256"]
            files[cand["file"]] = {"sha256": sha_file(path),
                                   "decoded_note": "decoded_sha256 in manifest",
                                   "timing_sha256": td,
                                   "probe": {k: probe[k] for k in
                                              ("codec", "width", "height", "frame_count",
                                               "r_frame_rate", "light")}}
            if sha_file(path) != cand["sha256"]:
                problems.append(f"{cand['file']}: sha mismatch")
    tids = set()
    for trial in manifest["trials"]:
        if trial["id"] in tids:
            problems.append(f"duplicate trial {trial['id']}")
        tids.add(trial["id"])
        shot = next((s for s in manifest["shots"] if s["id"] == trial["shot_id"]), None)
        if shot is None:
            problems.append(f"{trial['id']}: unknown shot")
            continue
        cands = {c["id"] for c in shot["candidates"]}
        if trial["A"] not in cands or trial["B"] not in cands or trial["A"] == trial["B"]:
            problems.append(f"{trial['id']}: bad A/B")
    stray = sorted(str(p.relative_to(output)).replace("\\", "/")
                   for p in (output / "media").rglob("*") if p.is_file())
    expected = {c["file"] for s in manifest["shots"] for c in s["candidates"]}
    problems += [f"{n}: unexpected file" for n in stray if n not in expected]
    return problems, files


def ratings_present(output):
    roots = [output / "ratings", output / "key"]
    for root in roots:
        if root.is_dir():
            for p in root.rglob("*.jsonl"):
                if p.is_file() and p.read_bytes().strip():
                    return p
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--stream", required=True)
    parser.add_argument("--ffmpeg", required=True)
    parser.add_argument("--ffprobe", required=True)
    parser.add_argument("--work-dir", required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    for tool in (args.stream, args.ffmpeg, args.ffprobe):
        if not Path(tool).is_file():
            raise Failure(f"executable not found: {tool}")
    R.FFMPEG, R.STREAM = args.ffmpeg, args.stream
    C.ORDER = "D>J>V"
    plan_raw, plan = load_plan(args.plan)
    check_runtime(plan, args.stream, args.ffmpeg, args.ffprobe)
    output, staging = Path(args.output), Path(args.work_dir)
    drive = str(staging.resolve())[:2].upper()
    if not drive.startswith("C:"):
        raise Failure(f"--work-dir {staging} must be a local C: path")
    hit = ratings_present(output)
    if hit:
        raise Failure(f"refusing render: ratings present at {hit}; would invalidate user session")
    if output.exists() and any(output.iterdir()) and not args.resume:
        raise Failure(f"{output} is not empty; refusing to mix with earlier output")
    if args.resume and not (staging / "brightness_state.json").is_file():
        raise Failure("resume requested but no valid staging state")
    if not args.resume and (staging / "brightness_state.json").is_file():
        raise Failure("staging state exists; use --resume or a fresh --work-dir")
    manifest, key = build_all(plan_raw, plan, args.ffmpeg, args.stream,
                              args.ffprobe, staging, output)
    problems, files = verify_output(output, manifest, key, args.ffprobe)
    manifest_raw = (output / "manifest.json").read_bytes()
    verification = {"schema": 1,
                    "status": "passed" if not problems else "failed",
                    "manifest_sha256": sha_bytes(manifest_raw),
                    "protocol_sha256": sha_bytes(plan_raw),
                    "counts": {"shots": len(manifest["shots"]),
                               "candidates": sum(len(s["candidates"]) for s in manifest["shots"]),
                               "trials": len(manifest["trials"]),
                               "rendered_cells": sum(len(s["cells"]) for s in key["shots"]),
                               "planned_edges": sum(len(s["edges"]) for s in key["shots"]),
                               "identical_edges": sum(e["trial_id"] is None for s in key["shots"] for e in s["edges"]),
                               "files": len(files)},
                    "problems": problems, "files": files}
    atomic_json(output / "verification.json", verification)
    if problems or verification["status"] != "passed":
        print(f"verification FAILED: {len(problems)} problem(s)", file=sys.stderr)
        for problem in problems[:20]:
            print(" ", problem, file=sys.stderr)
        sys.exit(1)
    if (output / "manifest.json").read_bytes() != manifest_raw:
        raise Failure("manifest changed during verification")
    print(f"verification passed: {verification['counts']}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Failure as error:
        print(f"FAILED: {error}", file=sys.stderr)
        sys.exit(1)
