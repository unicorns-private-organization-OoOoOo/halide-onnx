"""mpv slider viewer: 7 HDR10 levels per shot, instant level switch preserving time.
Launches mpv with a named-pipe IPC server; keystrokes 1-7/Left/Right switch via
loadfile + exact seek, Enter/Space accept. Random start level per shot. Logs
{shot, chosen_level, start_level, seconds, condition, censored} per accept to
G:/state-aware/director/slider.jsonl. Skips shots already logged.
Run: python slider_view.py [--shot ID] [--condition NAME] [--mpv PATH]"""
import json
import msvcrt
import os
import random
import subprocess
import sys
import time
from pathlib import Path

import win32file

SHOTS = Path("G:/state-aware/slider1/shots.json")
OUT = Path("G:/state-aware/slider1")
LOG = Path("G:/state-aware/director/slider.jsonl")
MPV = "C:/mpv/mpv.exe"
LOOKS = [round(1.0 + 0.1 * i, 1) for i in range(7)]
CONDITION = "calib-ok"


def logged_shots():
    done = set()
    if LOG.exists():
        for line in LOG.read_text().splitlines():
            try:
                done.add(json.loads(line)["shot"])
            except Exception:
                pass
    return done


class Ctl:
    def __init__(self, pipe):
        self.h = win32file.CreateFile(pipe, win32file.GENERIC_READ | win32file.GENERIC_WRITE,
                                      0, None, win32file.OPEN_EXISTING, 0, None)
        self.buf = b""
        self.rid = 0

    def cmd(self, *args):
        self.rid += 1
        win32file.WriteFile(self.h, (json.dumps({"command": list(args), "request_id": self.rid}) + "\n").encode())
        while True:
            while b"\n" not in self.buf:
                _, chunk = win32file.ReadFile(self.h, 65536)
                self.buf += chunk
            line, self.buf = self.buf.split(b"\n", 1)
            try:
                msg = json.loads(line.decode())
            except Exception:
                continue
            if isinstance(msg, dict) and msg.get("request_id") == self.rid:
                return msg
            if isinstance(msg, dict) and "event" in msg and "request_id" not in msg:
                continue
            return msg


def view_shot(shot, start_level, mpv):
    files = [str(OUT / shot["shot_id"] / f"look_{l:.1f}.mp4") for l in LOOKS]
    pipe = f"mpv-slider-{os.getpid()}-{int(time.time()) % 100000}"
    p = subprocess.Popen([mpv, f"--input-ipc-server={pipe}", "--loop-file=inf", "--keep-open=yes",
                          "--osd-level=3", files[start_level]])
    for _ in range(100):
        time.sleep(0.2)
        try:
            return p, Ctl("\\\\.\\pipe\\" + pipe)
        except Exception:
            if p.poll() is not None:
                raise RuntimeError("mpv exited early")
    p.terminate()
    raise RuntimeError("mpv ipc never appeared")


def main():
    condition = CONDITION
    mpv = MPV
    only = None
    for a in sys.argv[1:]:
        if a.startswith("--condition="):
            condition = a.split("=", 1)[1]
        elif a.startswith("--shot="):
            only = a.split("=", 1)[1]
        elif a.startswith("--mpv="):
            mpv = a.split("=", 1)[1]
    shots = json.loads(SHOTS.read_text())
    done = logged_shots()
    rng = random.Random(20261030)
    order = shots[:]
    rng.shuffle(order)
    if only:
        order = [s for s in order if s["shot_id"] == only]
    print("keys: 1-7 or arrows switch level (time preserved), Enter/Space accept, q quit-best-so-far")
    for shot in order:
        if shot["shot_id"] in done and not only:
            continue
        start_level = rng.randrange(7)
        cur = start_level
        files = [str(OUT / shot["shot_id"] / f"look_{l:.1f}.mp4") for l in LOOKS]
        start = time.time()
        p, ctl = view_shot(shot, start_level, mpv)
        ctl.cmd("show-text", f"{shot['shot_id']}  look {LOOKS[cur]:.1f} ({cur + 1}/7)", 2000)
        chosen = None
        while p.poll() is None:
            if msvcrt.kbhit():
                ch = msvcrt.getwch()
                if ch in "1234567":
                    n = int(ch) - 1
                    if n != cur:
                        t = (ctl.cmd("get_property", "time-pos") or {}).get("data") or 0
                        ctl.cmd("loadfile", files[n], "replace")
                        time.sleep(0.6)
                        ctl.cmd("seek", t, "absolute", "exact")
                        cur = n
                        ctl.cmd("show-text", f"{shot['shot_id']}  look {LOOKS[cur]:.1f} ({cur + 1}/7)", 1500)
                elif ch in ("\r", " ", "\x00"):
                    if ch == "\x00":
                        msvcrt.getwch()
                    chosen = cur
                    break
                elif ch == "q":
                    chosen = cur
                    break
            time.sleep(0.05)
        seconds = round(time.time() - start, 1)
        try:
            ctl.cmd("quit")
        except Exception:
            pass
        p.wait()
        if chosen is None:
            chosen = cur
        level = LOOKS[chosen]
        rec = {"shot": shot["shot_id"], "chosen_level": level, "start_level": LOOKS[start_level],
               "seconds": seconds, "condition": condition}
        if level == 1.0:
            rec["censored"] = "at-least"
        elif level == 1.6:
            rec["censored"] = "at-most"
        LOG.parent.mkdir(parents=True, exist_ok=True)
        with open(LOG, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"{shot['shot_id']}: logged {rec}", flush=True)
        if only:
            break


if __name__ == "__main__":
    main()
