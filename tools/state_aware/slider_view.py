"""mpv slider viewer: 7 HDR10 levels per shot, instant level switch preserving time.
mpv loads the 7-file playlist and slider_view.lua binds keys in the mpv window:
1-7/Left/Right switch level (time and pause preserved), Enter/Space accept,
q/Escape/window close abort the session without logging. Random start level per
shot. Logs {shot, chosen_level, start_level, seconds, condition[, censored]} per
accept. Skips shots already logged.
Run: python slider_view.py [--shot=ID] [--condition=NAME] [--mpv=PATH] [--root=DIR] [--log=PATH] [--ipc=NAME]"""
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path("G:/state-aware/slider1")
LOG = Path("G:/state-aware/director/slider.jsonl")
MPV = "C:/mpv/mpv.exe"
SCRIPT = Path(__file__).with_name("slider_view.lua")
LOOKS = [round(1.0 + 0.1 * i, 1) for i in range(7)]
CONDITION = "calib-ok"


def logged_shots(log):
    done = set()
    if log.exists():
        for line in log.read_text().splitlines():
            try:
                done.add(json.loads(line)["shot"])
            except Exception:
                pass
    return done


def resolve_mpv(mpv):
    if Path(mpv).is_file():
        return mpv
    found = shutil.which(mpv) or shutil.which("mpv")
    if not found:
        raise SystemExit(f"mpv not found: {mpv}")
    return found


def view_shot(shot_id, files, start_index, mpv, ipc, reasons):
    with tempfile.TemporaryDirectory(prefix="slider-") as tmp:
        session = Path(tmp) / "session.json"
        result = Path(tmp) / "result.json"
        session.write_text(json.dumps({"shot_id": shot_id, "looks": LOOKS, "start_index": start_index,
                                       "result_path": str(result), "reasons": reasons}))
        args = [mpv, f"--script={SCRIPT}", "--loop-file=inf", "--keep-open=yes", "--osd-level=1",
                f"--playlist-start={start_index}"]
        if ipc:
            args.append(f"--input-ipc-server={ipc}")
        args.append("--")
        args.extend(files)
        code = subprocess.run(args, env={**os.environ, "SLIDER_SESSION": str(session)}).returncode
        if not result.exists():
            return None
        if code != 0:
            return None
        return json.loads(result.read_text())


def main():
    condition = CONDITION
    mpv = MPV
    only = None
    root = ROOT
    log = LOG
    ipc = None
    for a in sys.argv[1:]:
        key, _, value = a.partition("=")
        if key == "--condition":
            condition = value
        elif key == "--shot":
            only = value
        elif key == "--mpv":
            mpv = value
        elif key == "--root":
            root = Path(value)
        elif key == "--log":
            log = Path(value)
        elif key == "--ipc":
            ipc = value
        else:
            raise SystemExit(f"unknown argument: {a}")
    mpv = resolve_mpv(mpv)
    shots = json.loads((root / "shots.json").read_text())
    reasons_path = root / "reasons.json"
    reasons = json.loads(reasons_path.read_text()) if reasons_path.exists() else []
    if reasons:
        print("after accepting a pick: move between levels, toggle reasons on broken levels, Enter to finish:\n  "
              + "  ".join(f"{r['key']}={r['name']}" for r in reasons), flush=True)
    done = logged_shots(log)
    rng = random.Random()
    order = shots[:]
    rng.shuffle(order)
    if only:
        order = [s for s in order if s["shot_id"] == only]
        if not order:
            raise SystemExit(f"shot not found: {only}")
    print("mpv keys: 1-7 or Left/Right switch level, Enter/Space accept, q/Escape abort session", flush=True)
    for shot in order:
        shot_id = shot["shot_id"]
        if shot_id in done and not only:
            continue
        files = [str(root / shot_id / f"look_{l:.1f}.mp4") for l in LOOKS]
        missing = [f for f in files if not Path(f).is_file()]
        if missing:
            raise SystemExit(f"missing slider files for {shot_id}: {missing}")
        start_index = rng.randrange(len(LOOKS))
        result = view_shot(shot_id, files, start_index, mpv, ipc, reasons)
        if result is None:
            print(f"{shot_id}: aborted, nothing logged", flush=True)
            return
        level = LOOKS[int(result["chosen_index"])]
        rec = {"shot": shot_id, "chosen_level": level, "start_level": LOOKS[start_index],
               "seconds": round(float(result["elapsed"]), 1), "condition": condition}
        if reasons:
            rec["marks"] = {f"{LOOKS[int(i)]:.1f}": names for i, names in (result.get("marks") or {}).items()}
        if level == LOOKS[0]:
            rec["censored"] = "at-most"
        elif level == LOOKS[-1]:
            rec["censored"] = "at-least"
        log.parent.mkdir(parents=True, exist_ok=True)
        with open(log, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"{shot_id}: logged {rec}", flush=True)
        if only:
            return


if __name__ == "__main__":
    main()
