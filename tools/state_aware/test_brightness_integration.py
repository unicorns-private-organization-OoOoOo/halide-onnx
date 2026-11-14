"""Opt-in real-video/mpv regressions: BRIGHTNESS_INTEGRATION=1 plus tool paths.

Required environment: BRIGHTNESS_FFMPEG, BRIGHTNESS_FFPROBE, BRIGHTNESS_MPV,
BRIGHTNESS_TEST_MEDIA. Tests use isolated files and headless mpv, never study ratings.
"""
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest
from unittest import mock

import brightness_review as review
import render_brightness as renderer


@unittest.skipUnless(os.environ.get("BRIGHTNESS_INTEGRATION") == "1", "opt-in real media integration")
class MediaIntegrityTests(unittest.TestCase):
    def setUp(self):
        candidate = os.environ.get("BRIGHTNESS_SCRIPT_UNDER_TEST")
        if candidate:
            patch = mock.patch.object(review, "SCRIPT", Path(candidate))
            patch.start()
            self.addCleanup(patch.stop)

    def test_source_change_with_preserved_size_and_mtime_rejects_cached_shot(self):
        ffmpeg, ffprobe = os.environ["BRIGHTNESS_FFMPEG"], os.environ["BRIGHTNESS_FFPROBE"]
        with tempfile.TemporaryDirectory(prefix="brightness-source-test-") as directory:
            base = Path(directory)
            variants = []
            for colour in ("black", "white"):
                path = base / (colour + ".mp4")
                subprocess.run([ffmpeg, "-v", "error", "-f", "lavfi", "-i",
                                f"color=c={colour}:s=256x144:r=24", "-frames:v", "2",
                                "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", str(path)],
                               capture_output=True, check=True, timeout=30)
                variants.append(path.read_bytes())
            size = max(map(len, variants)) + 1024
            variants = [data + struct.pack(">I4s", size - len(data), b"free") + bytes(size - len(data) - 8)
                        for data in variants]
            source_path = base / "source.mp4"
            source_path.write_bytes(variants[0])
            source = {"shot_id": "source", "title": "isolated fixture", "title_group": "fixture",
                      "path": str(source_path), "start": 0.0, "crop": [256, 144, 0, 0]}
            shot = {"id": "b01", "source": source}
            stage, output = base / "work", base / "output"
            stage.mkdir()
            (output / "media").mkdir(parents=True)
            capture = base / "capture"
            capture.mkdir()
            with mock.patch.object(renderer.R, "FFMPEG", ffmpeg):
                info, rate = renderer.SL.source_info(source, ffprobe)
                raw, height, frames, _ = renderer.C.decode_to_file(info, 0, 2 / 24, rate, capture, hwaccel=True)
                window_sha = renderer.sha_file(raw)
                stat = source_path.stat()
                source_path.write_bytes(variants[1])
                os.utime(source_path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
                self.assertEqual(source_path.stat().st_size, stat.st_size)
                self.assertEqual(source_path.stat().st_mtime, stat.st_mtime)
                candidate_path = output / "media/c01.mp4"
                candidate_path.write_bytes(b"opaque cached artifact")
                candidate = {"id": "c01", "file": "media/c01.mp4", "sha256": renderer.sha_file(candidate_path),
                             "decoded_sha256": "a" * 64}
                cells = [{"id": cid, "budget_factor": b, "amp_max": a, "candidate_id": "c01"}
                         for cid, b, a in renderer.CELL_SPECS]
                edges = [{"id": eid, "low": low, "high": high} for eid, low, high in sorted(renderer.EXPECTED_EDGES)]
                plan = {"seconds": 2 / 24, "shots": [shot], "edges": edges, "issues": []}
                plan_raw = json.dumps(plan).encode()
                key_shot = {"id": "b01", "source": source, "cells": cells, "edges": [],
                            "provenance": {"rate": rate, "height": height, "frames": frames}}
                record = {"window_sha": window_sha, "source_id": {"size": stat.st_size, "mtime": stat.st_mtime},
                          "candidates": [candidate], "cells": cells, "trials": [],
                          "manifest_shot": {"id": "b01", "critic_start_index": 0, "candidates": [candidate]},
                          "key_shot": key_shot}
                state = {"protocol_sha256": renderer.sha_bytes(plan_raw), "shot_order": ["b01"],
                         "code_sha256": renderer.code_hashes(),
                         "tool_sha256": {"stream": renderer.sha_file(ffmpeg), "ffmpeg": renderer.sha_file(ffmpeg),
                                         "ffprobe": renderer.sha_file(ffprobe)}, "shots": {"b01": record}}
                renderer.atomic_json(stage / "brightness_state.json", state)
                cached_bytes = candidate_path.read_bytes()
                with self.assertRaises(renderer.Failure):
                    renderer.build_all(plan_raw, plan, ffmpeg, ffmpeg, ffprobe, stage, output)
                self.assertEqual(candidate_path.read_bytes(), cached_bytes)

    def test_actual_mpv_resume_and_verdict_revision_keep_saved_issues(self):
        mpv = os.environ["BRIGHTNESS_MPV"]
        media = Path(os.environ["BRIGHTNESS_TEST_MEDIA"]).resolve()
        with tempfile.TemporaryDirectory(prefix="brightness-mpv-test-") as directory:
            root = Path(directory)
            (root / "ratings").mkdir()
            digest = hashlib.sha256(b"isolated real-player test").hexdigest()
            manifest = {"shots": [{"id": "s", "critic_start_index": 0,
                                    "candidates": [{"id": "c1", "file": str(media)}, {"id": "c2", "file": str(media)}]}],
                        "trials": [], "issues": [{"kind": "other", "label": "Other", "directions": ["other"], "require_note": True}]}
            initial = {"schema": 1, "manifest_sha256": digest, "phase": "critic", "shot_id": "s",
                       "candidate_id": "c1", "verdict": "reject",
                       "issues": [{"kind": "other", "direction": "other", "note": "Retain this saved issue exactly"}],
                       "elapsed_seconds": 1.0}
            log = root / "ratings/critic.jsonl"
            log.write_text(json.dumps(initial) + "\n", encoding="utf-8")
            driver = root / "driver.lua"
            driver.write_text('''local seen = {}
mp.register_event("file-loaded", function()
    local pos = mp.get_property_number("playlist-pos", -1)
    if seen[pos] then return end
    seen[pos] = true
    mp.add_timeout(0.1, function()
        if pos == 0 then
            mp.commandv("script-message-to", "brightness_review", "bright-verdict", "usable")
            mp.commandv("script-message-to", "brightness_review", "bright-side", "2")
        elseif pos == 1 then
            mp.commandv("script-message-to", "brightness_review", "bright-verdict", "uncertain")
            mp.commandv("script-message-to", "brightness_review", "bright-finish")
        end
    end)
end)
mp.add_timeout(10, function() mp.commandv("quit", "3") end)
''', encoding="utf-8")
            real_launch = review._run_mpv
            def headless_launch(*args, **kwargs):
                kwargs["extra_args"] = ("--no-config", "--load-scripts=no", "--vo=null", "--ao=null",
                                        "--pause=yes", f"--script={driver}")
                return real_launch(*args, **kwargs)
            lock = review._lock_ratings(root)
            try:
                with mock.patch.object(review, "_run_mpv", headless_launch):
                    self.assertTrue(review.run_critic(root, manifest, digest, mpv, None, lock))
            finally:
                lock.close()
            _, latest = review.load_ratings(root, manifest, digest)
            self.assertEqual(latest[("s", "c1")]["verdict"], "usable")
            self.assertEqual(latest[("s", "c1")]["issues"], initial["issues"])
            self.assertEqual(latest[("s", "c2")]["verdict"], "uncertain")
            rows = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(rows[0], initial)
            self.assertEqual(len(rows), 3)

    def test_switch_starts_at_saved_frame_and_preserves_pause_and_full_loop(self):
        mpv = os.environ["BRIGHTNESS_MPV"]
        media = Path(os.environ["BRIGHTNESS_TEST_MEDIA"]).resolve()
        with tempfile.TemporaryDirectory(prefix="brightness-switch-test-") as directory:
            root = Path(directory)
            session = {"mode": "preference", "start_index": 0, "A": "a", "B": "b",
                       "shot_id": "isolated", "trial_id": "p0", "manifest_sha256": "a" * 64,
                       "preference_log": str(root / "preferences.jsonl"),
                       "result_path": str(root / "result.json")}
            (root / "session.json").write_text(json.dumps(session), encoding="utf-8")
            driver = root / "driver.lua"
            driver.write_text('''local utils = require "mp.utils"
local phase, rows, loads = "initial", {}, {}
local function record(name)
    rows[#rows + 1] = {name=name, time=mp.get_property_number("time-pos", -1),
        paused=mp.get_property_bool("pause", false), side=mp.get_property_number("playlist-pos", -1),
        start=mp.get_property("file-local-options/start")}
end
mp.add_hook("on_load", 100, function()
    loads[#loads + 1] = {phase=phase, start=mp.get_property("file-local-options/start")}
end)
mp.register_event("playback-restart", function()
    local expected = phase
    mp.add_timeout(0.05, function()
        if phase ~= expected then return end
        if phase == "initial" then
            phase = "seeked"
            mp.commandv("seek", "2", "absolute+exact")
        elseif phase == "seeked" then
            record("paused_before")
            phase = "switched_paused"
            mp.commandv("script-message-to", "brightness_review", "bright-side", "2")
        elseif phase == "switched_paused" then
            record("paused_after")
            phase = "switched_playing"
            mp.set_property_bool("pause", false)
            mp.commandv("script-message-to", "brightness_review", "bright-side", "1")
        elseif phase == "switched_playing" then
            record("playing_after")
            mp.set_property_bool("pause", true)
            phase = "near_end"
            local last = mp.get_property_number("duration") - 1 / mp.get_property_number("container-fps")
            mp.commandv("seek", tostring(last), "absolute+exact")
        elseif phase == "near_end" then
            record("near_end_before")
            phase = "near_end_switched"
            mp.commandv("script-message-to", "brightness_review", "bright-side", "2")
        elseif phase == "near_end_switched" then
            record("near_end_after")
            phase = "looped"
            mp.set_property_number("speed", 8)
            mp.set_property_bool("pause", false)
        elseif phase == "looped" then
            mp.set_property_bool("pause", true)
            record("loop_restart")
            phase = "complete"
            local f = assert(io.open(os.getenv("BRIGHT_SWITCH_RESULT"), "w"))
            f:write(utils.format_json({rows=rows,loads=loads}))
            f:close()
            mp.commandv("script-message-to", "brightness_review", "bright-choice", "same")
        end
    end)
end)
mp.add_timeout(15, function() mp.msg.error("switch test timeout: " .. phase); mp.commandv("quit", "3") end)
''', encoding="utf-8")
            env = dict(os.environ, BRIGHT_SESSION=str(root / "session.json"),
                       BRIGHT_SWITCH_RESULT=str(root / "positions.json"))
            result = subprocess.run([mpv, "--no-config", "--load-scripts=no", "--vo=null", "--ao=null",
                                     "--pause=yes", "--loop-file=inf", "--keep-open=yes",
                                     f"--script={review.SCRIPT}", f"--script={driver}", "--", str(media), str(media)],
                                    env=env, capture_output=True, encoding="utf-8", timeout=20)
            self.assertEqual(result.returncode, 0, (result.stdout, result.stderr))
            positions = json.loads((root / "positions.json").read_text())
            rows = {row["name"]: row for row in positions["rows"]}
            self.assertEqual(rows["paused_after"]["side"], 1)
            self.assertTrue(rows["paused_after"]["paused"])
            self.assertAlmostEqual(rows["paused_before"]["time"], rows["paused_after"]["time"], places=3)
            self.assertFalse(rows["playing_after"]["paused"])
            self.assertEqual(rows["playing_after"]["side"], 0)
            self.assertAlmostEqual(rows["near_end_before"]["time"], rows["near_end_after"]["time"], places=3)
            self.assertTrue(rows["near_end_after"]["paused"])
            self.assertLess(rows["loop_restart"]["time"], 1.0)
            self.assertEqual(rows["near_end_after"]["start"], "none")
            loads = {row["phase"]: row["start"] for row in positions["loads"]}
            self.assertAlmostEqual(float(loads["switched_paused"]), rows["paused_before"]["time"], places=3)
            self.assertAlmostEqual(float(loads["near_end_switched"]), rows["near_end_before"]["time"], places=3)
            preference = json.loads((root / "preferences.jsonl").read_text())
            self.assertEqual(preference["choice"], "same")
            self.assertEqual(set(preference["visited"]), {"a", "b"})

    def test_switch_errors_exit_two_and_preserve_confirmed_ratings(self):
        mpv = os.environ["BRIGHTNESS_MPV"]
        media = Path(os.environ["BRIGHTNESS_TEST_MEDIA"]).resolve()
        for failure in ("missing_destination", "rejected_start_option"):
            with self.subTest(failure=failure), tempfile.TemporaryDirectory(prefix="brightness-switch-error-") as directory:
                root = Path(directory)
                (root / "ratings").mkdir()
                digest = hashlib.sha256(failure.encode()).hexdigest()
                destination = root / "missing.mp4" if failure == "missing_destination" else media
                manifest = {"shots": [{"id": "s", "critic_start_index": 0,
                                        "candidates": [{"id": "c1", "file": str(media)},
                                                       {"id": "c2", "file": str(destination)}]}],
                            "trials": [{"id": "p1", "shot_id": "s", "A": "c1", "B": "c2", "start_index": 0}],
                            "issues": [{"kind": "other", "directions": ["other"], "require_note": True}]}
                preference = {"schema": 1, "manifest_sha256": digest, "phase": "preference", "trial_id": "p1",
                              "shot_id": "s", "choice": "same", "A": "c1", "B": "c2", "start_index": 0,
                              "visited": ["c1", "c2"], "elapsed_seconds": 2.0}
                pref_path = root / "ratings/preferences.jsonl"
                pref_path.write_text(json.dumps(preference) + "\n", encoding="utf-8")
                pref_bytes = pref_path.read_bytes()
                original = {"schema": 1, "manifest_sha256": digest, "phase": "critic", "shot_id": "s",
                            "candidate_id": "c1", "verdict": "reject",
                            "issues": [{"kind": "other", "direction": "other", "note": "Keep this confirmed issue"}],
                            "elapsed_seconds": 1.0}
                critic_path = root / "ratings/critic.jsonl"
                critic_path.write_text(json.dumps(original) + "\n", encoding="utf-8")
                script = review.SCRIPT
                if failure == "rejected_start_option":
                    script = root / "brightness_review.lua"
                    script.write_text('''local original_set = mp.set_property
mp.set_property = function(name, value)
    if name == "file-local-options/start" and value ~= "none" then
        return original_set(name, "invalid-time-for-error-test")
    end
    return original_set(name, value)
end
dofile(''' + json.dumps(review.SCRIPT.resolve().as_posix()) + ''')
''', encoding="utf-8")
                driver = root / "driver.lua"
                driver.write_text('''local sent = false
mp.register_event("playback-restart", function()
    if sent then return end
    sent = true
    mp.add_timeout(0.1, function()
        mp.commandv("script-message-to", "brightness_review", "bright-verdict", "usable")
        mp.commandv("script-message-to", "brightness_review", "bright-side", "2")
    end)
end)
mp.add_timeout(8, function() mp.commandv("quit", "3") end)
''', encoding="utf-8")
                real_launch = review._run_mpv
                observed_exits = []
                def headless_launch(*args, **kwargs):
                    kwargs["extra_args"] = ("--no-config", "--load-scripts=no", "--vo=null", "--ao=null",
                                            "--pause=yes", f"--script={driver}")
                    result = real_launch(*args, **kwargs)
                    observed_exits.append(result)
                    return result
                lock = review._lock_ratings(root)
                try:
                    with mock.patch.object(review, "SCRIPT", script), mock.patch.object(review, "_run_mpv", headless_launch):
                        with self.assertRaises(review.SessionError):
                            review.run_critic(root, manifest, digest, mpv, None, lock)
                finally:
                    lock.close()
                self.assertEqual(observed_exits, [{"status": "error", "returncode": 2}])
                self.assertEqual(pref_path.read_bytes(), pref_bytes)
                preferences, latest = review.load_ratings(root, manifest, digest)
                self.assertEqual(preferences["p1"], preference)
                self.assertEqual(latest[("s", "c1")]["verdict"], "usable")
                self.assertEqual(latest[("s", "c1")]["issues"], original["issues"])
                self.assertNotIn(("s", "c2"), latest)
                rows = [json.loads(line) for line in critic_path.read_text(encoding="utf-8").splitlines()]
                self.assertEqual(rows[0], original)
                self.assertEqual(len(rows), 2)


if __name__ == "__main__":
    unittest.main()
