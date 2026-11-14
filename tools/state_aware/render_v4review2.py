import json, random, shutil, subprocess, tempfile
from pathlib import Path
import numpy as np
import render_ab as R
import render_calib2 as C2
R.FFMPEG = "C:/converter-project/halide-onnx-scene-director/cmake-build-director/_deps/ffmpegsdk-src/bin/ffmpeg.exe"
R.STREAM = "C:/converter-project/halide-onnx-scene-director/cmake-build-director/bin/Release/state_aware_stream.exe"
FFPROBE = "C:/converter-project/halide-onnx-scene-director/cmake-build-director/_deps/ffmpegsdk-src/bin/ffprobe.exe"
plan = json.loads(Path("G:/state-aware/director/v4-port-3-evidence/plan.json").read_text())
rng = random.Random(plan["seed"])
key = {}
out = Path("G:/state-aware/v4review2")
assert not out.exists() or not any(out.iterdir()), "review dir not empty"
with tempfile.TemporaryDirectory(prefix="v4review2_") as tmp:
    staging = Path(tmp)
    for n, pair in enumerate(plan["pairs"], 1):
        work = Path(tmp) / pair["id"]
        work.mkdir()
        rate = C2.source_rate(FFPROBE, pair["source"])
        raw, height, frames, decode_cmd = C2.decode_to_file(pair["source"], float(pair["start"]), float(plan["seconds"]), rate, work)
        sides = {}
        measured = []
        commands = {"decode": decode_cmd}
        for side in ("v3", "v4"):
            cfg = pair[side]
            order = cfg["order"]
            scmd = [R.STREAM, str(R.WIDTH), str(height), order, "1.6", "4", str(cfg["emult"]), str(cfg["look"])]
            if order == "D>J>V":
                scmd += ["700", "ptw,taper,sky", "shot"]
            enc = R.encode_command(height, rate, work / (pair["id"] + "_" + side + ".hevc"))
            fb = R.WIDTH * height * 6
            maxc, maxf, written = 0.0, 0.0, 0
            with open(raw, "rb") as src, open(work / (side + ".serr"), "wb") as se, open(work / (side + ".eerr"), "wb") as ee:
                st = subprocess.Popen(scmd, stdin=src, stdout=subprocess.PIPE, stderr=se)
                en = subprocess.Popen(enc, stdin=subprocess.PIPE, stderr=ee)
                try:
                    while True:
                        fr = st.stdout.read(fb)
                        if not fr:
                            break
                        assert len(fr) == fb, (pair["id"], side, len(fr))
                        codes = np.frombuffer(fr, "<u2").reshape(3, height, R.WIDTH) >> 6
                        br = R.PQ_NITS[codes.max(axis=0)]
                        maxc = max(maxc, float(br.max()))
                        maxf = max(maxf, float(br.mean()))
                        en.stdin.write(fr)
                        written += 1
                finally:
                    en.stdin.close()
                    st.stdout.close()
                    sc, ec = st.wait(), en.wait()
            if not (sc == 0 and ec == 0 and written == frames):
                raise RuntimeError((pair["id"], side, sc, ec, written, frames, open(work / (side + ".serr"), "rb").read()[-2000:]))
            measured.append((int(np.ceil(maxc)), int(np.ceil(maxf))))
            commands[side] = {"stream": scmd, "encode": enc}
            sides[side] = work / (pair["id"] + "_" + side + ".hevc")
        light = (max(m[0] for m in measured), max(m[1] for m in measured))
        labels = ["A", "B"]
        rng.shuffle(labels)
        mapping = dict(zip(labels, ["v3", "v4"]))
        entry = {"source": pair["source"], "start": pair["start"], "seconds": plan["seconds"], "fps": rate,
                 "width": R.WIDTH, "height": height, "frames": frames, "light": list(light),
                 "control": pair["v3"] == pair["v4"], "v3": pair["v3"], "v4": pair["v4"],
                 "commands": {k: ([str(x) for x in v["stream"]], [str(x) for x in v["encode"]]) if isinstance(v, dict) else [str(x) for x in v] for k, v in commands.items()}}
        sides_done = {}
        for label, side in mapping.items():
            if side in sides_done:
                shutil.copyfile(sides_done[side], staging / (pair["id"] + "_" + label + ".mkv"))
                entry[label] = side
                continue
            hevc = sides[side]
            hevc.write_bytes(R.insert_sei(hevc.read_bytes(), R.hdr10_sei(*light)))
            cmd = [R.FFMPEG, "-hide_banner", "-loglevel", "error", "-nostdin", "-y", "-r", rate, "-i", str(hevc),
                   "-c", "copy", "-color_primaries", "bt2020", "-color_trc", "smpte2084", "-colorspace", "bt2020nc",
                   "-color_range", "tv", str(staging / (pair["id"] + "_" + label + ".mkv"))]
            C2.run_checked(cmd, "mux " + pair["id"] + "_" + label)
            hevc.unlink()
            sides_done[side] = staging / (pair["id"] + "_" + label + ".mkv")
            entry[label] = side
        key[pair["id"]] = entry
        print("rendered " + str(n) + "/" + str(len(plan["pairs"])) + " " + pair["id"], flush=True)
    out.mkdir(parents=True, exist_ok=True)
    for pair in plan["pairs"]:
        for label in ("A", "B"):
            shutil.copyfile(staging / (pair["id"] + "_" + label + ".mkv"), out / (pair["id"] + "_" + label + ".mkv"))
Path("G:/state-aware/v4review2/key.json").write_text(json.dumps({"seed": plan["seed"], "plan": "G:/state-aware/director/v4-port-3-evidence/plan.json", "pairs": key}, indent=1))
Path("G:/state-aware/v4review2/README.txt").write_text("v4 review 2: v3 vs v4 formation (HEVC Main10, PQ, BT.2020, HDR10). Compare <id>_A.mkv and <id>_B.mkv on an HDR display. Write one line per pair: <id>: A / B / same [optional: detail, colour, skin, whites, blacks, brightness, artefacts]. key.json holds the answers: open it only after scoring.\n" + "\n".join("  " + p["id"] + ":" for p in plan["pairs"]) + "\n")
print("staged ok")
