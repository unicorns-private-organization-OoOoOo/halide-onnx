"""SD3 relabel on v4: per-shot look in [1.0, 1.6] from the preference model, detail fixed at 1.0.

Each of the 220 SD2 shots (same title/start, 3 s window) is measured with calib_observe on D>J>V at looks 1.1, 1.25 and
1.5 (every 6th frame) plus YuNet face coverage; the label is the look on a 0.05 grid in [1.0, 1.6] (the SD-net output
range 1.0 + 0.6 sigmoid) that maximises the fitted preference utility. Observer features are only measured at 1.1, 1.25
and 1.5: grid looks between them are linear interpolations and looks below 1.1 or above 1.5 are linear extrapolations,
not new measurements. Each label carries its shot's manifest weight (default 1.0). Windows are cached and resumable;
serial G: I/O.
Run: python make_sd_labels_v4.py --preference preference.json --native EXE --model ONNX --ffmpeg EXE"""
import argparse
import json
import sys
import types
from pathlib import Path

import cv2
import numpy as np

import calib_features as C
import render_ab as R
import sd_preference as P
import sample_weights as SW

SD2 = Path("G:/state-aware/sd-labels")
OUT = Path("G:/state-aware/sd-labels-v4")
GRID = np.round(np.arange(1.0, 1.6001, 0.05), 2)
SECONDS = 3.0
SAMPLE_EVERY = 6


def shot_pair(shot, inventory):
    record = json.loads((SD2 / shot["file"]).read_text())
    source = next(s for s in inventory["sources"]
                  if s["title"] == shot["title"] and record["part"] in Path(s["path"]).name)
    return {"uid": shot["file"], "source": source, "start": float(shot["start"]), "seconds": SECONDS}


def label(entry, weights):
    utility = [float(P.phi(entry, float(look), 1.0, True) @ weights) for look in GRID]
    return float(GRID[int(np.argmax(utility))]), utility


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--preference", required=True)
    parser.add_argument("--native", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--ffmpeg", required=True)
    args = parser.parse_args()
    R.FFMPEG = args.ffmpeg
    preference = json.loads(Path(args.preference).read_text())
    weights = np.array([preference["weights"][n] for n in P.NAMES])
    inventory = json.loads(Path("G:/state-aware/inventory-v2.json").read_text())
    shots = json.loads((SD2 / "manifest.json").read_text())
    windows = OUT / "windows"
    windows.mkdir(parents=True, exist_ok=True)
    measure = types.SimpleNamespace(sample_every=SAMPLE_EVERY, native=args.native, order="D>J>V")
    config = {"order": "D>J>V", "native_sha256": C.sha256(args.native), "model_sha256": C.sha256(args.model),
              "sample_every": SAMPLE_EVERY, "looks": list(C.LOOKS), "detail_mult": 1.0}
    detector = cv2.FaceDetectorYN.create(args.model, "", (640, 640), 0.6, 0.3, 5000)
    labels = []
    for number, shot in enumerate(shots, 1):
        pair = shot_pair(shot, inventory)
        signature, identity = C.window_signature(pair, config)
        path = windows / f"{Path(shot['file']).stem}.json"
        cached = json.loads(path.read_text()) if path.exists() else None
        if cached is None or cached.get("signature") != signature:
            cached = C.measure_window(pair, signature, identity, measure, detector, path)
        agg = cached["aggregate"]
        entry = {"looks": agg["looks"], "face": agg["faces"]["face_fraction"]["mean"]}
        look, utility = label(entry, weights)
        labels.append({"file": shot["file"], "title": shot["title"], "start": shot["start"], "look": look,
                       "weight": SW.explicit(shot, f"SD2 shot {shot['file']}", 1.0),
                       "emult": 1.0, "sd2_look": shot["look"], "sd2_emult": shot["emult"],
                       "face_fraction": entry["face"], "utility": [round(u, 6) for u in utility],
                       "window": path.name})
        print(f"{number}/{len(shots)} {shot['file']} look {look}", flush=True)
    (OUT / "manifest.json").write_text(json.dumps({"grid": GRID.tolist(), "config": config,
                                                   "preference": str(Path(args.preference).resolve()),
                                                   "labels": labels}, indent=1))


if __name__ == "__main__":
    try:
        main()
    except (C.Failure, KeyError, OSError, StopIteration, ValueError) as error:
        print(f"make_sd_labels_v4: {type(error).__name__}: {error}", file=sys.stderr)
        sys.exit(1)
