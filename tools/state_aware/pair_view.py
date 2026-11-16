"""mpv blind A/B pair viewer: instant A<->B switch preserving time, then log pick.

Run: python pair_view.py --set calib5 [--condition NAME] [--pair NN] [--log PATH]
     [--mpv PATH] [--root DIR] [--ipc NAME]
Keys (in mpv window): Tab or 1/2 switch side, a/b pick A/B, A/B (shift) slight
preference, s same, x skip, k/w/l/c/d/h/r toggle tags, q/Escape abort session.
After a pick, the terminal prompts for an optional note. Never shows settings.
"""
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path("G:/state-aware")
LOG = Path("G:/state-aware/director/preferences.jsonl")
MPV = "C:/mpv/mpv.exe"
SCRIPT = Path(__file__).with_name("pair_view.lua")
CONDITION = "normal-room"


def logged_clips(log, set_name):
    done = set()
    if log.exists():
        for line in log.read_text().splitlines():
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            if rec.get("set") == set_name:
                done.add(rec.get("clip"))
    return done


def resolve_mpv(mpv):
    if Path(mpv).is_file():
        return mpv
    found = shutil.which(mpv) or shutil.which("mpv")
    if not found:
        raise SystemExit(f"mpv not found: {mpv}")
    return found


def view_pair(clip, files, start_index, mpv, ipc, extra_args=()):
    with tempfile.TemporaryDirectory(prefix="pair-") as tmp:
        session = Path(tmp) / "session.json"
        result = Path(tmp) / "result.json"
        session.write_text(json.dumps({"clip": clip, "start_index": start_index,
                                       "result_path": str(result)}))
        args = [mpv, f"--script={SCRIPT}", "--loop-file=inf", "--keep-open=yes",
                "--osd-level=1", f"--playlist-start={start_index}", *extra_args]
        if ipc:
            args.append(f"--input-ipc-server={ipc}")
        args.append("--")
        args.extend(files)
        code = subprocess.run(args, env={**os.environ, "PAIR_SESSION": str(session)}).returncode
        if not result.exists():
            return None
        if code != 0:
            return None
        return json.loads(result.read_text())


def main():
    set_name = None
    condition = CONDITION
    mpv = MPV
    only = None
    root = ROOT
    log = LOG
    ipc = None
    argv = sys.argv[1:]
    vals = {}
    i = 0
    while i < len(argv):
        a = argv[i]
        key, eq, value = a.partition("=")
        if not eq:
            if key.startswith("--") and i + 1 < len(argv) and not argv[i + 1].startswith("--"):
                value = argv[i + 1]
                i += 1
            else:
                raise SystemExit(f"unknown argument: {a}")
        vals[key] = value
        i += 1
    set_name = vals.get("--set")
    condition = vals.get("--condition", CONDITION)
    mpv = vals.get("--mpv", MPV)
    only_arg = vals.get("--pair")
    only = None if only_arg is None else (only_arg if only_arg.startswith("pair") else "pair" + only_arg.zfill(2))
    root = Path(vals.get("--root", str(ROOT)))
    log = Path(vals.get("--log", str(LOG)))
    ipc = vals.get("--ipc")
    unknown = set(vals) - {"--set", "--condition", "--mpv", "--pair", "--root", "--log", "--ipc"}
    if unknown:
        raise SystemExit(f"unknown argument: {sorted(unknown)}")
    if not set_name:
        raise SystemExit("usage: python pair_view.py --set <name> [--condition NAME]")
    mpv = resolve_mpv(mpv)
    key_path = root / set_name / "key.json"
    if not key_path.is_file():
        raise SystemExit(f"key.json not found: {key_path}")
    key = json.loads(key_path.read_text())
    clips = sorted(key.keys())
    if only:
        if only not in key:
            raise SystemExit(f"pair not found: {only}")
        clips = [only]
    done = logged_clips(log, set_name)
    rng = random.Random()
    print("mpv keys: Tab/1/2 switch, a/b pick, A/B slight, s same, x skip, "
          "k/w/l/c/d/h/r tags, q/Esc abort", flush=True)
    for clip in clips:
        if clip in done and not only:
            continue
        files = [str(root / set_name / f"{clip}_A.mkv"),
                 str(root / set_name / f"{clip}_B.mkv")]
        missing = [f for f in files if not Path(f).is_file()]
        if missing:
            raise SystemExit(f"missing pair files for {clip}: {missing}")
        entry = key[clip]
        settings = entry.get("settings", {})
        start_index = rng.randrange(2)
        print(f"{clip}: viewing (side hidden)...", flush=True)
        result = view_pair(clip, files, start_index, mpv, ipc)
        if result is None:
            print(f"{clip}: aborted, nothing logged", flush=True)
            return
        pick = result["pick"]
        if pick == "skip":
            print(f"{clip}: skipped, nothing logged", flush=True)
            continue
        note = input("note (enter to skip): ").strip()
        rec = {"set": set_name, "clip": clip, "title": entry.get("title"),
               "start": entry.get("start"), "A": settings.get("A"),
               "B": settings.get("B"), "pick": pick, "tags": result["tags"],
               "note": note, "condition": condition,
               "strength": result["strength"],
               "seconds": round(float(result["elapsed"]), 1),
               "viewer": "pair_view"}
        log.parent.mkdir(parents=True, exist_ok=True)
        with open(log, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"{clip}: logged {rec}", flush=True)
        if only:
            return


if __name__ == "__main__":
    main()
