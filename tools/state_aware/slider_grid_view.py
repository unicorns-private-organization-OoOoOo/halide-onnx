"""mpv grid slider: pick colour and white per shot from a chroma x Path to White grid of HDR10 renders.

slider_grid_view.lua binds keys in the mpv window: Left/Right colour, Up/Down white (playback position and pause kept),
r recognised from an earlier sitting, n white makes no visible difference, Enter/Space accept, q/Escape/close stop
without logging. Each shot starts at its seeded cell; logged shots are skipped on rerun.
Graphics proxy DLLs beside mpv (ReShade's dxgi.dll) stay out: mpv runs from a hard-linked mirror without them,
reading the original portable_config."""
import argparse
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

SCRIPT = Path(__file__).with_name("slider_grid_view.lua")
PROXIES = {"dxgi.dll", "d3d9.dll", "d3d11.dll", "d3d12.dll", "opengl32.dll", "dinput8.dll"}


def player(mpv):
    source = mpv.parent
    if not any((source / name).exists() for name in PROXIES):
        return [str(mpv)]
    mirror = Path(os.environ["LOCALAPPDATA"]) / "slider-mpv"
    mirror.mkdir(exist_ok=True)
    for path in source.iterdir():
        if path.suffix.lower() in (".exe", ".dll") and path.name.lower() not in PROXIES and not (mirror / path.name).exists():
            os.link(path, mirror / path.name)
    config = source / "portable_config"
    return [str(mirror / mpv.name), *([f"--config-dir={config}"] if config.is_dir() else [])]


def view(mpv, root, shot, grid, ipc):
    colours, whites = len(grid["chroma"]), len(grid["white"])
    files = [root / shot["shot_id"] / f"c{i}w{j}.mp4" for i in range(colours) for j in range(whites)]
    if missing := [f for f in files if not f.is_file()]:
        raise SystemExit(f"missing grid files for {shot['shot_id']}: {missing}")
    with tempfile.TemporaryDirectory(prefix="slider-grid-") as tmp:
        session, result = Path(tmp) / "session.json", Path(tmp) / "result.json"
        session.write_text(json.dumps({"shot_id": shot["shot_id"], "sizes": [colours, whites], "start": shot["start"],
                                       "result_path": str(result)}))
        command = [*mpv, f"--script={SCRIPT}", "--loop-file=inf", "--keep-open=yes", "--osd-level=1", "--title=slider",
                   f"--playlist-start={shot['start'][0] * whites + shot['start'][1]}",
                   *([f"--input-ipc-server={ipc}"] if ipc else []), "--", *map(str, files)]
        code = subprocess.run(command, env={**os.environ, "SLIDER_GRID_SESSION": str(session)}).returncode
        return json.loads(result.read_text()) if code == 0 and result.exists() else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--condition", default="normal-room")
    parser.add_argument("--mpv", default="C:/mpv/mpv.exe")
    parser.add_argument("--shot")
    parser.add_argument("--ipc")
    args = parser.parse_args()
    found = args.mpv if Path(args.mpv).is_file() else shutil.which("mpv")
    if not found:
        raise SystemExit(f"mpv not found: {args.mpv}")
    mpv = player(Path(found))
    grid = json.loads((args.root / "grid.json").read_text())
    shots = json.loads((args.root / "shots.json").read_text())
    done = {json.loads(line)["shot"] for line in args.log.read_text().splitlines() if line.strip()} if args.log.exists() else set()
    if args.shot:
        shots = [s for s in shots if s["shot_id"] == args.shot]
        if not shots:
            raise SystemExit(f"shot not found: {args.shot}")
    print("mpv keys: Left/Right colour, Up/Down white, r seen before, n no white difference, Enter accept, q stop", flush=True)
    for shot in shots:
        if shot["shot_id"] in done and not args.shot:
            continue
        result = view(mpv, args.root, shot, grid, args.ipc)
        if result is None:
            print(f"{shot['shot_id']}: stopped, nothing logged", flush=True)
            return
        c, w = int(result["colour_index"]), int(result["white_index"])
        record = {"shot": shot["shot_id"], "chroma": grid["chroma"][c], "white": grid["white"][w],
                  "start": {"chroma": grid["chroma"][shot["start"][0]], "white": grid["white"][shot["start"][1]]},
                  "seconds": round(float(result["elapsed"]), 1), "condition": args.condition,
                  "seen_before": bool(result["seen_before"]), "no_white_difference": bool(result["no_white_difference"])}
        censored = {}
        for axis, index in (("chroma", c), ("white", w)):
            if index in (0, len(grid[axis]) - 1):
                censored[axis] = "at-most" if index == 0 else "at-least"
        if censored:
            record["censored"] = censored
        args.log.parent.mkdir(parents=True, exist_ok=True)
        with args.log.open("a") as f:
            f.write(json.dumps(record) + "\n")
        print(f"{shot['shot_id']}: logged", flush=True)


if __name__ == "__main__":
    main()
