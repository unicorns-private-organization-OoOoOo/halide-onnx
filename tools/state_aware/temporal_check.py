"""Consecutive-frame check on validation clips: flicker of the enhancement residual and global
exposure pumping from per-frame budget scaling.

Each clip is 48 consecutive frames from the middle of a long validation scene. Chains: E>F,
D@4>E>F (native) and JD4 (joint rule, then native F). Pumping is the frame-to-frame change of
log(mean Y_out / mean Y_F): zero means the chain follows F's own exposure exactly."""
import json
from pathlib import Path

import numpy as np

import extract as X
import joint_rule as J
import joint_sweep as JS
import metrics as M
import stages as S

FFMPEG = "C:/converter-project/halide-onnx-lib/cmake-build-release/_deps/ffmpegsdk-src/bin/ffmpeg.exe"
CLIPS = Path("G:/state-aware/clips")
OUT = Path("G:/state-aware/runs/m4-temporal")
LENGTH, PER_TITLE = 48, 2
ONLY = set(filter(None, __import__("os").environ.get("SA_CLIPS", "").split(",")))
OUT = Path(__import__("os").environ.get("SA_TEMPORAL_OUT", str(OUT)))


def clip_frames(source, scene, index):
    start = (scene["first_frame"] + scene["last_frame"]) // 2 - LENGTH // 2
    picks = {f: "clip" for f in range(start, start + LENGTH)}
    target = CLIPS / source["title"] / f"scene_{index:03d}"
    if target.exists() and len(list(target.glob("*.png"))) == LENGTH:
        return sorted(target.glob("*.png"))
    files, _ = X.extract_source(FFMPEG, source, picks, 1920, lambda f: target / f"frame_{f:06d}.png")
    return [files[f] for f in sorted(files)]


def run_clip(paths):
    outputs = {"F": [], "E>F": [], "D@4>E>F": [], "JD4": []}
    sources = []
    JS.WORK.mkdir(parents=True, exist_ok=True)
    source_file, scratch, out = JS.WORK / "tmp.x0", JS.WORK / "tmp.xe", JS.WORK / "tmp.out"
    for path in paths:
        x0 = S.load_frame(path)
        h, w = x0.shape[:2]
        JS.write(x0, source_file)
        sources.append(x0)
        outputs["F"].append(JS.native(source_file, h, w, "F", 1.0, out))
        outputs["E>F"].append(JS.native(source_file, h, w, "E>F", 1.6, out))
        outputs["D@4>E>F"].append(JS.native(source_file, h, w, "D>E>F@4", 1.6, out))
        xe, _ = J.Joint(x0, S.code_step(8), "floor4").run(1.6, g_max=3.5)
        JS.write(xe, scratch)
        outputs["JD4"].append(JS.native(scratch, h, w, "F", 1.0, out, budget_from=source_file))
    base_mean = np.array([(o @ S.WGT).mean() for o in outputs["F"]])
    result = {}
    for name, frames in outputs.items():
        if name == "F":
            continue
        means = np.array([(o @ S.WGT).mean() for o in frames])
        lit = base_mean > 0.5
        ratio = np.log(np.where(lit, means, 1.0) / np.where(lit, base_mean, 1.0))
        pairs = lit[1:] & lit[:-1]
        step = np.abs(np.diff(ratio))[pairs] if pairs.any() else np.zeros(1)
        absolute = np.abs(np.diff(means - base_mean))
        flicker = [M.temporal_flicker(sources[t:t + 2], frames[t:t + 2], outputs["F"][t:t + 2])["flicker_mean"]
                   for t in range(0, len(frames) - 1, 4)]
        zeros = [np.zeros_like(frames[0])] * 2
        absolute_flicker = [M.temporal_flicker(sources[t:t + 2], frames[t:t + 2], zeros)["flicker_mean"]
                            for t in range(0, len(frames) - 1, 4)]
        result[name] = {"pump_step_mean": float(step.mean()), "pump_step_max": float(step.max()),
                        "exposure_range": float(ratio[lit].max() - ratio[lit].min()) if lit.any() else 0.0,
                        "abs_step_max_nits": float(absolute.max()), "dark_frames": int((~lit).sum()),
                        "flicker_mean": float(np.nanmean(flicker)),
                        "output_flicker": float(np.nanmean(absolute_flicker)),
                        "output_flicker_F": float(np.nanmean([M.temporal_flicker(sources[t:t + 2], outputs["F"][t:t + 2], zeros)["flicker_mean"]
                                                              for t in range(0, len(frames) - 1, 4)])),
                        "budget_over": int(sum(M.safety(o, s, 1000.0)["budget_use"] > 1 + 1e-4 for o, s in zip(frames, sources)))}
    return result


def main():
    inventory = json.loads(Path("G:/state-aware/inventory-v2.json").read_text())
    split = json.loads(Path(__file__).with_name("split.json").read_text())
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    OUT.mkdir(parents=True, exist_ok=True)
    for source in inventory["sources"]:
        if source["role"] != "sdr" or source["title"] not in split["validation"]:
            continue
        long_scenes = sorted(enumerate(source["scenes"]), key=lambda s: s[1]["first_frame"] - s[1]["last_frame"])
        for index, scene in long_scenes[:PER_TITLE]:
            if scene["last_frame"] - scene["first_frame"] < LENGTH + 2:
                continue
            if ONLY and f"{source['title']}:{index}" not in ONLY:
                continue
            result = run_clip(clip_frames(source, scene, index))
            row = {"title": source["title"], "source": source["path"], "scene": index, **result}
            rows.append(row)
            with open(OUT / "records.jsonl", "a") as sink:
                sink.write(json.dumps(row) + "\n")
            print(source["title"], index, {k: round(v["pump_step_max"], 5) for k, v in result.items()}, flush=True)
    lines = ["# Consecutive-frame check (validation, 48-frame clips)", "",
             "| chain | pump step mean | pump step max | exposure range (log) | residual flicker vs F | output flicker | F output flicker | over-budget frames |",
             "|---|---|---|---|---|---|---|---|"]
    for name in ("E>F", "D@4>E>F", "JD4"):
        values = [r[name] for r in rows]
        lines.append(f"| {name} | {np.mean([v['pump_step_mean'] for v in values]):.2e} | {np.max([v['pump_step_max'] for v in values]):.2e} | "
                     f"{np.max([v['exposure_range'] for v in values]):.2e} | {np.mean([v['flicker_mean'] for v in values]):.3f} | "
                     f"{np.mean([v['output_flicker'] for v in values]):.3f} | {np.mean([v['output_flicker_F'] for v in values]):.3f} | "
                     f"{sum(v['budget_over'] for v in values)} |")
    lines.append(f"\n{len(rows)} clips × {LENGTH} frames.")
    text = "\n".join(lines) + "\n"
    (OUT / "report.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
